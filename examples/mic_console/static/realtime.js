// Live connections to ElevenLabs, kept the way Pipecat and our engine keep them: the caller is transcribed while
// speaking, so the text is ready the moment Cuewise closes the turn. Only single-use tokens reach the page.
import { post } from './core.js';

const STT = 'wss://api.elevenlabs.io/v1/speech-to-text/realtime?';
// A turn's final text usually comes 0.4-1.1 s after its commit. After ANSWER_MS the turn goes with what was heard
// live, and the final, when it comes, is recognised as already used.
const ANSWER_MS = 800;
// The service answers no commit of audio it heard no words in, so a turn with no words heard yet gets QUIET_MS for
// its first words before it counts as a noise; its audio then stays with the next turn.
const QUIET_MS = 400;
// Entities follow the timed text only when some were found.
const ENTITY_MS = 300;
// Live text already used stops waiting for its final after OWED_MS: the service may never send one.
const OWED_MS = 4000;
const KEEP = 30 * 16000;       // samples of the open turn kept for a replacement connection

// One instance per microphone. It measures each packet's loudness against the caller's own voice: a far sound does
// not start a turn or stop the agent, and is not sent to speech-to-text.
export class RoomGuard {
  constructor() {
    this.voice = -40;
    this.floor = -72;
    this.tail = 0;
    this.playback = [];
    this.resetTurn();
  }
  resetTurn() {
    this.recent = [];
    this.count = 0;
  }
  filter(packet) {
    const levels = [];
    for (let i = 0; i < 512; i += 128) {
      let energy = 0;
      for (let j = i; j < i + 128; j++) energy += packet.mic[j] ** 2;
      levels.push(10 * Math.log10(1e-10 + energy / 128 / 32768 ** 2));
    }
    // An isolated click in one 8 ms interval cannot establish a voice.
    levels.sort((a, b) => a - b);
    const level = levels[2];
    this.floor += (level < this.floor ? 0.15 : 0.006) * (level - this.floor);
    const threshold = Math.max(-53, Math.min(-40, this.voice - 21), Math.min(-45, this.floor + 9));
    packet.near = level >= threshold;
    let pass = packet.near || packet.playing;
    if (packet.playing) {
      this.playback.push(packet.near);
      if (this.playback.length > 27) this.playback.shift();
      packet.veto = this.playback.filter(Boolean).length < 4;
    } else {
      this.playback.length = 0;
    }
    if (packet.near) {
      this.tail = 5;
      if (!packet.playing) this.voice += (level > this.voice ? 0.15 : 0.018) * (level - this.voice);
    } else if (this.tail > 0) {
      this.tail--;
      pass = true;
    }
    // Only speech-to-text loses the far sounds; Cuewise always hears the microphone as it is.
    packet.pass = pass;
    this.threshold = threshold;
  }
  // Account for the packet only after its detector frame returns. A batch
  // can straddle a reply boundary and must never lend it future evidence.
  observe(near) {
    this.recent.push(near);
    if (this.recent.length > 27) this.recent.shift();
    this.count += Number(near);
  }
  get speech() { return this.count >= 4; }
  get overlap() { return this.recent.filter(Boolean).length >= 4; }
}
const FRESH_MS = 10 * 60000;   // a token is single use and lasts 15 minutes

export const join = (...parts) => parts.filter(Boolean).join(' ').replace(/\s+/g, ' ').trim();

// Acknowledgements never take the floor (the list our engine uses).
const ACK = new Set(['okay', 'ok', 'right', 'yeah', 'yep', 'yup', 'yes', 'sure', 'uh huh', 'uh-huh', 'mm hmm', 'mm-hmm',
  'mm', 'mhm', 'hmm', 'got it', 'gotcha', 'i see', 'oh', 'ah', 'alright', 'cool']);
const words = (text) => (text || '').toLowerCase().replace(/[^\p{L}\p{M}\p{N}\s'-]/gu, ' ').split(/\s+/).filter(Boolean);

// Entities that point at their own text in this transcript, so a late set is never pinned on the wrong turn.
const fits = (text, entities) => Array.isArray(entities) && entities.every((e) =>
  Number.isInteger(e.start_char) && Number.isInteger(e.end_char) && e.end_char <= text.length &&
  (typeof e.text !== 'string' || text.slice(e.start_char, e.end_char) === e.text));

// The words heard over the agent that the agent itself is not saying.
export const callerWords = (heard, agentText) => {
  const own = new Set(words(agentText));
  return words(heard).filter((w) => !own.has(w)).join(' ');
};

// What the caller said over the agent, once two of their words came through that the agent itself is not saying
// (Pipecat's words rule). Echo of the agent's own voice never counts. Null when that has not happened.
export function floorWords(heard, agentText) {
  const said = words(heard), own = new Set(words(agentText));
  const theirs = said.filter((w) => !own.has(w));
  if (theirs.length < 2 || ACK.has(said.join(' '))) return null;
  return theirs.length * 2 > said.length ? heard.trim() : theirs.join(' ');
}

// A token asked for ahead, so opening a connection never waits on the server.
export class Tokens {
  constructor(sid, kind) { Object.assign(this, { sid, kind, next: null }); }
  ask() {
    const got = post('/api/agent/realtime?sid=' + this.sid, { kind: this.kind }).then((r) => r.token);
    got.catch(() => {});
    return { got, at: performance.now() };
  }
  take() {
    const now = this.next && performance.now() - this.next.at < FRESH_MS ? this.next : this.ask();
    this.next = this.ask();
    return now.got;
  }
}

// Words that mostly repeat `used`: the final of a turn that already went with its live text.
const repeats = (used, text) => {
  const said = new Set(words(text)), was = words(used);
  return was.length > 0 && was.filter((w) => said.has(w)).length * 5 >= was.length * 3;
};

// One transcript connection for the whole call, collecting everything it finalises the way Pipecat's user
// aggregator does. `take()` closes the caller's turn and resolves to { text, words, entities, samples, ms, final,
// noise } with all that was finalised since the last turn, or null while there is no working connection. `cut()`
// closes a segment that is not the caller's (the agent's turn). `onWords` sees the live words.
export class Ears {
  constructor(tokens, settings = {}, onWords = null) {
    Object.assign(this, { tokens, settings, onWords });
    this.queue = [];        // packets and commit marks not sent yet
    this.since = [];        // packets of the open segment, sent again if the connection is replaced
    this.finals = [];       // finalised text since the last turn: { text, words, entities }
    this.owed = [];         // live text already used for a commit whose final has not come yet
    this.failures = [];
    this.reason = null;
    this.waiter = null;
    this.open();
  }

  async open() {
    this.ready = false;
    this.seen = {};
    this.sent = this.base = 0;
    this.partial = '';
    this.plain = null;
    this.owed = [];
    for (const f of this.finals) f.words = null;      // times from a closed connection no longer line up
    let token;
    try { token = await this.tokens.take(); } catch (error) { return this.lost('no token: ' + error.message); }
    if (this.closed) return;
    const s = this.settings, q = new URLSearchParams({ token, model_id: 'scribe_v2_realtime', audio_format: 'pcm_16000',
      commit_strategy: 'manual' });
    if (s.timed) q.set('include_timestamps', 'true');
    if (s.detect) q.set('entity_detection', s.detect);
    if (s.language) q.set('language_code', s.language);
    const socket = this.socket = new WebSocket(STT + q);
    socket.onmessage = ({ data }) => this.receive(socket, data);
    socket.onclose = (e) => { if (socket === this.socket) this.lost(`closed (${e.code}${e.reason ? ': ' + e.reason : ''})`); };
  }

  receive(socket, data) {
    if (socket !== this.socket || this.closed) return;
    let msg;
    try { msg = JSON.parse(data); } catch { return; }
    const type = msg.message_type || '', s = this.settings;
    this.seen[type] = (this.seen[type] || 0) + 1;
    if (type === 'session_started') {
      this.ready = true;
      return this.flush();
    }
    if (type === 'partial_transcript') {
      this.partial = msg.text || '';
      if (this.partial.trim() && this.waiter?.hold) this.commitTurn(this.waiter);
      return this.onWords?.(this.partial);
    }
    if (type === 'committed_transcript' && s.timed) {      // the timed copy follows with the same text
      this.plain = msg.text || '';
      return;
    }
    if (type === 'committed_transcript' || type === 'committed_transcript_with_timestamps') {
      this.plain = null;
      return this.final(msg.text || '', type === 'committed_transcript' ? null : msg.words || []);
    }
    if (type === 'committed_transcript_entities') {
      const last = this.finals.at(-1);
      if (last && !last.entities && fits(last.text, msg.entities)) last.entities = msg.entities;
      return this.wake();
    }
    if (msg.error || /error|exceeded|throttled/.test(type)) this.lost(join(type, msg.error || msg.message));
  }

  final(text, words) {
    const now = performance.now();
    this.owed = this.owed.filter((o) => now - o.at < OWED_MS);
    const used = this.owed.findIndex((o) => repeats(o.text, text));
    if (used >= 0) return void this.owed.splice(0, used + 1);   // finals come in order: earlier ones never will
    const mark = this.waiter?.mark?.sent ? this.waiter.mark : null;     // a split of the service's own has no times
    if (text.trim()) {
      const from = (mark?.from ?? 0) / 16000;
      this.finals.push({ text, words: mark && words && words.map((w) => ({ ...w, start: w.start - from, end: w.end - from })) });
    }
    if (mark) this.waiter.answered = true;
    this.wake();
  }

  wake() {
    const w = this.waiter;
    if (!w?.answered) return;
    const last = this.finals.at(-1);
    if (this.settings.detect && last && !last.entities) {
      w.entity ??= setTimeout(() => this.give(w), ENTITY_MS);
      return;
    }
    this.give(w);
  }

  push(mic) {
    if (this.closed) return;
    this.since.push(mic);
    if (this.since.length * mic.length > KEEP) this.since.shift();
    this.queue.push(mic);
    this.flush();
  }

  // Sends whole 128 ms chunks. One packet is held back, so a commit always travels with audio.
  flush() {
    if (!this.ready || this.closed) return;
    while (this.queue.length) {
      const at = this.queue.findIndex((item) => !(item instanceof Int16Array));
      const audio = at < 0 ? this.queue.length - 1 : at;
      const mark = at >= 0 && at <= 4 ? this.queue[at] : null;
      if (!mark && audio < 4) return;
      const parts = this.queue.splice(0, mark ? at : Math.min(4, audio));
      if (mark) this.queue.shift();
      if (!parts.length && !mark) return;
      if (!parts.length) parts.push(new Int16Array(512));
      const bytes = parts.map((p) => String.fromCharCode(...new Uint8Array(p.buffer, p.byteOffset, p.byteLength))).join('');
      try {
        this.socket.send(JSON.stringify({ message_type: 'input_audio_chunk', audio_base_64: btoa(bytes), sample_rate: 16000,
          commit: Boolean(mark) }));
      } catch (error) { return this.lost('send failed: ' + error.message); }
      this.sent += parts.reduce((n, p) => n + p.length, 0);
      if (mark) {
        mark.sent = true;
        mark.from = this.base;
        mark.samples = this.sent - this.base;
        this.base = this.sent;
      }
    }
  }

  // Closes the caller's turn.
  take() {
    if (this.waiter) this.give(this.waiter);
    if (this.closed || this.dead) return Promise.resolve(null);
    return new Promise((resolve) => {
      const w = this.waiter = { resolve, at: performance.now() };
      w.timer = setTimeout(() => this.give(w), ANSWER_MS + (this.ready ? 0 : QUIET_MS));
      if (!this.ready || this.partial.trim()) this.commitTurn(w);
      else if (this.finals.length) this.give(w);
      else w.hold = setTimeout(() => this.give(w), QUIET_MS);
    });
  }

  commitTurn(w) {        // sends the commit that closes the turn and waits for its final
    clearTimeout(w.hold);
    w.hold = null;
    w.mark = { take: true };
    w.live = this.partial.trim();     // partials from here on belong to the next segment
    this.partial = '';
    this.queue.push(w.mark);
    this.since = [];
    this.flush();
  }

  give(w) {
    if (this.waiter !== w) return;
    this.waiter = null;
    for (const t of [w.timer, w.hold, w.entity]) clearTimeout(t);
    const finals = this.finals, unanswered = Boolean(w.mark && !w.answered);
    const heard = unanswered ? (this.plain ?? w.live ?? '').trim() : '';
    if (unanswered && !w.mark.sent && this.queue.includes(w.mark)) this.queue.splice(this.queue.indexOf(w.mark), 1);
    // Nothing live to go on: a full request hears this turn instead.
    if (unanswered && !heard && !finals.length) return w.resolve(null);
    this.finals = [];
    if (heard && w.mark.sent) this.owed.push({ text: heard, at: performance.now() });
    if (unanswered) this.plain = null;
    const texts = [...finals.map((f) => f.text.trim()), heard].filter(Boolean), text = texts.join(' ');
    let at = 0;
    const entities = [];
    for (const f of finals) {
      const lead = f.text.length - f.text.trimStart().length;
      for (const e of f.entities || []) entities.push({ ...e, start_char: e.start_char - lead + at, end_char: e.end_char - lead + at });
      at += f.text.trim().length + 1;
    }
    const timed = !heard && finals.length > 0 && finals.every((f) => f.words);
    w.resolve({ text, words: timed ? finals.flatMap((f) => f.words) : null, entities, samples: w.mark?.samples ?? 0,
      ms: Math.round(performance.now() - w.at), final: !heard, noise: !w.mark && !text, stream: true });
  }

  // The agent's turn: its echo, if the service heard any, is closed off and its final dropped when it comes.
  cut() {
    if (this.waiter) this.give(this.waiter);
    const heard = this.partial.trim();
    this.finals = [];
    this.partial = '';
    if (!heard || this.closed || this.dead) return;
    this.owed.push({ text: heard, at: performance.now() });
    this.queue.push({ cut: true });
    this.since = [];
    this.flush();
  }

  state() {     // what this connection had done, for the note when a turn went with its live text
    const got = Object.entries(this.seen).map(([type, n]) => `${type.replace(/_transcript/, '')} ${n}`).join(', ');
    return `${this.ready ? 'connected' : 'never connected'}${got ? '; got ' + got : '; nothing received'}`;
  }

  lost(reason) {
    this.reason = reason;
    this.failures = [...this.failures.filter((t) => performance.now() - t < 30000), performance.now()];
    if (this.failures.length >= 3) this.dead = reason;     // a bad key or plan: stop trying for this call
    if (this.waiter) {
      const w = this.waiter;
      this.waiter = null;
      for (const t of [w.timer, w.hold, w.entity]) clearTimeout(t);
      w.resolve(null);
    }
    const old = this.socket;
    this.socket = null;
    old?.close();
    this.queue = [...this.since];
    if (!this.closed && !this.dead) this.open();
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    if (this.waiter) this.give(this.waiter);
    this.queue = [];
    this.since = [];
    const old = this.socket;
    this.socket = null;
    old?.close();
  }
}
