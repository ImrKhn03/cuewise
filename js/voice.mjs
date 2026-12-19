// One local Full model per process. Create a separate call() per conversation.
import { loadCuewise, languageList, validateTurnProfile } from './cuewise.mjs';

const required = ['end_of_turn', 'will_continue', 'barge_in', 'backchannel', 'echo',
  'sentence_complete', 'phone_line', 'noise', 'speaking_rate'];
const zero = Buffer.alloc(256000);
function isSilent(pcm) {
  return Buffer.isBuffer(pcm) && pcm.length > 0 && pcm.length <= zero.length &&
    pcm.length % 2 === 0 && pcm.equals(zero.subarray(0, pcm.length));
}
const durations = new Map([['free', 1], ['yes_no', 1], ['digits', 2], ['date', 1.5],
  ['name', 1.5], ['address', 2], ['email', 2]]);

function checkWords(words) {
  if (!Array.isArray(words)) throw new TypeError('Expected timestamped words');
  let previous = 0;
  for (const w of words) {
    if (typeof w.text !== 'string' || !Number.isFinite(w.start) || !Number.isFinite(w.end)
        || w.start < previous || w.end <= w.start) throw new TypeError('Invalid or unordered word timing');
    previous = w.start;
  }
}

export function suggestedSettings(words = [], nextAnswer = 'free', baseMs = 350) {
  checkWords(words);
  if (!durations.has(nextAnswer) || !Number.isSafeInteger(baseMs) || baseMs < 0) {
    throw new RangeError('Invalid provider options');
  }
  const wpm = words.length >= 6 ? words.length * 60 / (words.at(-1).end - words[0].start) : 160;
  const speed = Math.min(1.15, Math.max(.85, 1 + (wpm / 160 - 1) * .5));
  const hints = nextAnswer === 'digits' ? ['zero', 'oh', 'double'] :
    nextAnswer === 'email' ? ['at', 'dot', 'underscore'] : [];
  return { tts_speed: Number(speed.toFixed(2)), stt_end_of_turn_ms: Math.floor(baseMs * durations.get(nextAnswer)),
    keyword_hints: hints };
}

// Text-only speculation. Only "use" permits reusing a draft after final confirmation.
export class DraftTracker {
  #previous = '';
  #draft = '';

  reset() {
    const action = this.#draft ? 'cancel' : 'wait';
    this.#previous = this.#draft = '';
    return action;
  }

  update(text, cue, final = false) {
    if (typeof text !== 'string' || typeof final !== 'boolean') throw new TypeError('Invalid transcript');
    const normalized = text.trim().replace(/\s+/g, ' ');
    if (!['wait', 'end_turn'].includes(cue?.action)) return this.reset();
    const repeated = normalized === this.#previous;
    this.#previous = normalized;
    if (this.#draft && normalized !== this.#draft) {
      this.#draft = '';
      return 'cancel';
    }
    if (cue.action === 'end_turn' && final) {
      const ready = Boolean(this.#draft);
      this.reset();
      return ready ? 'use' : 'wait';
    }
    if (this.#draft) return 'keep';
    const stable = cue.request_stable != null ? cue.request_stable >= .8 :
      cue.sentence_complete >= .8 && cue.will_continue != null && cue.will_continue < .3;
    if (normalized && cue.action === 'wait' && (repeated || final) && stable) {
      this.#draft = normalized;
      return 'start';
    }
    return 'wait';
  }
}

// Separate recording branch. Caller supplies finalized timestamps and private-word indices.
// Never feed the masked recording back to inference.
export class ReviewedRecording {
  #start = 0;
  #pending = Buffer.alloc(0);
  #masks = [];
  #closed = false;

  push(pcm) {
    if (this.#closed) throw new Error('Recording closed');
    if (!Buffer.isBuffer(pcm) || pcm.length % 2) throw new TypeError('Expected PCM16');
    if (pcm.length + this.#pending.length > 30 * 32000) throw new RangeError('Review pending recording first');
    this.#pending = Buffer.concat([this.#pending, pcm]);
  }

  release(throughSeconds, words, { sensitive = [], bleep = [], paddingMs = 50 } = {}) {
    if (this.#closed) throw new Error('Recording closed');
    checkWords(words);
    const end = Math.floor(throughSeconds * 16000);
    const count = end - this.#start;
    if (!Number.isFinite(throughSeconds) || count < 0 || count * 2 > this.#pending.length ||
        !Number.isFinite(paddingMs) || paddingMs < 0) throw new RangeError('Invalid review interval');
    const indices = new Set(sensitive);
    for (const i of indices) {
      if (!Number.isInteger(i) || i < 0 || i >= words.length) throw new RangeError('Invalid sensitive index');
    }
    const blocked = new Set(bleep.map(w => w.toLowerCase()));
    const masks = [...this.#masks];
    words.forEach(({ text, start, end }, i) => {
      const token = text.toLowerCase().replace(/^[.,!?;:]+|[.,!?;:]+$/g, '');
      const mute = indices.has(i) || /[@\p{Number}]/u.test(token);
      if (!mute && !blocked.has(token)) return;
      const from = Math.max(0, Math.floor(start * 16000 - paddingMs * 16));
      if (from < this.#start) throw new Error('Late mask overlaps released audio');
      masks.push({ from, to: Math.ceil(end * 16000 + paddingMs * 16), mute });
    });
    const out = Buffer.from(this.#pending.subarray(0, count * 2));
    for (const { from, to, mute } of masks.sort((a, b) => Number(a.mute) - Number(b.mute))) {
      for (let i = Math.max(from, this.#start); i < Math.min(end, to); i++) {
        out.writeInt16LE(mute ? 0 : Math.trunc(4000 * Math.sin(2 * Math.PI * i / 16)), 2 * (i - this.#start));
      }
    }
    this.#masks = masks.filter(m => m.to > end);
    this.#pending.fill(0, 0, count * 2);
    this.#pending = this.#pending.subarray(count * 2);
    this.#start = end;
    return out;
  }

  close() {
    this.#pending.fill(0);
    this.#masks = [];
    this.#closed = true;
  }
}

export async function loadFull({ model = 'runs/full-v094/timed/cuewise-full.onnx',
                                 policy = {}, threads = 4, parallel = 1, python, maxPending = 8, languages,
                                 turnProfile = 'general' } = {}) {
  const engine = await loadCuewise({ model, policy, threads, parallel, python, maxPending, languages, turnProfile });
  const outputs = new Set([...engine.info.heads, ...engine.info.skills]);
  if (!engine.info.hears_agent || !engine.info.languages.length || !required.every(k => outputs.has(k))) {
    await engine.close();
    throw new Error('Expected a Full graph with the core audio outputs');
  }
  // A queued decision becomes useless when more speech arrives. Keep at most one
  // queued snapshot per caller. Never reuse buffers owned by the host.
  const queue = new Map();
  let running = 0;
  let stopping = false;
  function discard(key) {
    const job = queue.get(key);
    if (job) {
      queue.delete(key);
      job.resolve(null);
    }
  }
  function pump() {
    while (!stopping && running < parallel && queue.size) {
      const [key, job] = queue.entries().next().value;
      queue.delete(key);
      running++;
      engine.predict(job.pcm, job.options).then(job.resolve, job.reject).finally(() => {
        running--;
        pump();
      });
    }
  }
  return {
    info: engine.info,
    live: engine.live,
    close() {
      stopping = true;
      for (const key of queue.keys()) discard(key);
      return engine.close();
    },
    call({ roomGuard = false, languages, turnProfile: profile = turnProfile } = {}) {
      if (typeof roomGuard !== 'boolean') throw new TypeError('roomGuard must be a boolean');
      validateTurnProfile(engine.info, profile);
      const selection = languages === undefined ? undefined : languageList(engine.info, languages) ?? null;
      const key = Symbol();
      let generation = 0;
      let closed = false;
      let vadBuffer = Buffer.alloc(0), playback = Buffer.alloc(0), vadBusy = false, speaking = false;
      let samples = 0, on = 0, off = 0;
      const draft = new DraftTracker();
      const recording = new ReviewedRecording();
      return {
        draft, recording, suggestedSettings,
        // Await each packet on the same call. A speech_end is only the start of a possible pause.
        async vad(pcm, agentAudio) {
          if (closed || stopping) throw new Error('Call closed');
          if (!engine.info.skills.includes('voice_activity')) throw new Error('Model lacks voice_activity');
          if (vadBusy) throw new Error('Await the previous VAD packet');
          if (!Buffer.isBuffer(pcm) || !pcm.length || pcm.length > 2048 || pcm.length % 2) {
            throw new TypeError('Expected 1 to 1024 samples of 16 kHz PCM16');
          }
          if (agentAudio != null && (!Buffer.isBuffer(agentAudio) || agentAudio.length !== pcm.length)) {
            throw new TypeError('Supply a matching playback packet');
          }
          vadBusy = true;
          try {
            const history = Buffer.concat([vadBuffer, pcm]).subarray(-40960);
            const ref = Buffer.concat([playback, agentAudio ?? zero.subarray(0, pcm.length)]).subarray(-40960);
            const result = await engine.predict(history, { vadOnly: true, roomGuard, agentAudio: agentAudio ? ref : undefined });
            const { probability } = result;
            if (closed || stopping) return null;
            vadBuffer = history;
            playback = ref;
            const n = pcm.length / 2;
            samples += n;
            on = probability >= .5 ? on + n : 0;
            off = probability < .35 ? off + n : 0;
            let event = null;
            if (!speaking && on >= 1024) { speaking = true; event = 'speech_start'; }
            else if (speaking && off >= 1536) { speaking = false; event = 'speech_end'; }
            return { ...result, speaking, event, at_ms: samples / 16, silence_ms: off / 16 };
          } finally {
            vadBusy = false;
          }
        },
        // Call from the VAD as soon as new caller speech starts. Cancel any outstanding host timer too.
        resume() { generation++; discard(key); return draft.reset(); },
        async predict(pcm, options = {}) {
          if (closed || stopping) throw new Error('Call closed');
          const { silenceMs = 0, agentSpeaking = false, agentAudio, rawEchoWhenSilent = false, overlapMs } = options;
          const allowed = options.languages === undefined ? selection : languageList(engine.info, options.languages) ?? null;
          const selectedProfile = validateTurnProfile(engine.info, options.turnProfile === undefined ? profile : options.turnProfile);
          if (overlapMs != null && (!Number.isSafeInteger(overlapMs) || overlapMs < 0)) throw new RangeError('Invalid overlapMs');
          if (typeof rawEchoWhenSilent !== 'boolean') throw new TypeError('Invalid rawEchoWhenSilent');
          if (typeof agentSpeaking !== 'boolean') throw new TypeError('Invalid speaker state');
          if (!Number.isFinite(silenceMs) || silenceMs < 0) throw new RangeError('Invalid silenceMs');
          for (const audio of agentAudio == null ? [pcm] : [pcm, agentAudio]) {
            if (!Buffer.isBuffer(audio) || !audio.length || audio.length % 2 || audio.length > zero.length) {
              throw new TypeError('Expected PCM16 up to eight seconds');
            }
          }
          const id = ++generation;
          discard(key);
          if (isSilent(pcm)) {
            const action = agentSpeaking ? 'ignore' : 'wait';
            return { action, cue: { action }, noAudio: true };
          }
          if (running + queue.size >= maxPending) throw new Error('Cuewise worker is busy');
          const havePlayback = agentAudio && !isSilent(agentAudio);
          const answer = await new Promise((resolve, reject) => {
            const delayed = running >= parallel;
            queue.set(key, { resolve, reject, pcm: delayed ? Buffer.from(pcm) : pcm,
              options: { silenceMs, agentSpeaking, rawEchoWhenSilent, overlapMs, languages: allowed,
                turnProfile: selectedProfile,
                agentAudio: delayed && havePlayback ? Buffer.from(agentAudio) : havePlayback ? agentAudio : undefined } });
            pump();
          });
          if (!answer || stopping || id !== generation) return null;
          // No playback signal means there is no evidence for the echo decision.
          if (!havePlayback && !rawEchoWhenSilent) delete answer.cue.echo;
          return answer;
        },
        close() {
          closed = true; generation++; discard(key); vadBuffer.fill(0); playback.fill(0);
          recording.close(); return draft.reset();
        },
      };
    },
  };
}
