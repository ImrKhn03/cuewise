// Cuewise decides when to commit speech, answer and yield. The provider stages may overlap.
import { $, S, on, emit, api, post, toast, kept } from './core.js';
import { log, amend } from './view.js';
import { Ears, Tokens, join, floorWords, callerWords } from './realtime.js';
import { Voice, LIVE_VOICE, readReply, readLead, pcmFloats, playAlone } from './voice.js';
import { agent as chosen, ready, keyHint } from './settings.js';

// job: the reply being prepared. carry: the first turn of a dropped reply, heard again with the next one.
// playing: the reply being spoken. cut: how much of an interrupted reply was heard. count: numbers the exchanges.
// tokens, ears, voice: the live connections (Pipecat's shape). ears hears the caller for the whole call, the agent's
// own turns cut out of it; voice is the next reply's voice. floor: words said over the agent before it stopped.
// heard: the words heard so far while the agent talks. taken: the caller stopped the agent, so their words over it
// are already cut out and start their turn.
const T = { job: null, carry: null, playing: null, cut: null, count: 0, warned: false, tokens: null, ears: null,
  voice: null, floor: null, heard: '', taken: false, speed: undefined, noted: new Set() };

const path = (name) => '/api/agent/' + name + '?sid=' + S.sid;
function closeLive() {
  for (const name of ['ears', 'voice']) T[name] = T[name]?.close() ?? null;
}

function note(title, text) {       // a problem worth saying once per call, not on every turn
  if (T.noted.has(title + text)) return;
  T.noted.add(title + text);
  log({ type: 'info', t: S.clock, title, text });
}

function listen() {
  const s = chosen();
  if (S.mode !== 'agent' || !S.running || !T.tokens || T.ears) return;
  T.ears = new Ears(T.tokens.stt, { language: s.language, timed: Boolean(s.mask || s.pace), detect: s.mask?.detect },
    (text) => {
      if (T.playing) heardOver(T.heard = text);
      // Words after the caller started again: the reply on its way is dropped. A noise alone never does it.
      else if (T.job?.resumed && !T.job.greeting && text.trim() && (!S.audio?.guard || S.audio.guard.speech)) drop(T.job);
    });
}

function prepareVoice() {
  const s = chosen();
  if (!T.tokens || !LIVE_VOICE(s.tts_model) || (T.voice && !T.voice.done)) return;
  T.voice?.close();
  T.voice = new Voice(T.tokens.tts, { tts_model: s.tts_model, voice: s.voice, speed: s.pace ? T.speed : undefined });
}

// The voice connection for this reply, already open when it was prepared at the start of the caller's turn.
async function liveVoice(settings) {
  if (!T.tokens) return null;
  if (!LIVE_VOICE(settings.tts_model)) {
    note('Slow voice model', `${settings.tts_model} cannot stream on ElevenLabs' live voice connection, so every reply waits for a full request. Choose eleven_flash_v2_5 for live calls.`);
    return null;
  }
  prepareVoice();
  const voice = T.voice;
  T.voice = null;
  try {
    return await voice.opened.then(() => voice);
  } catch (error) {
    note('Live voice unavailable', `${error.message}. This reply used a full request.`);
    voice.close();
    return null;
  }
}

// The caller's own words over the agent stop it once two come through that the agent is not saying (Pipecat's rule).
function heardOver(text) {
  const playing = T.playing, s = chosen();
  if (!playing || !s.wordStop || (S.audio?.guard && !S.audio.guard.overlap)) return;
  const theirs = floorWords(text, playing.voice ? playing.voice.text : playing.text);
  if (!theirs) return;
  T.floor = theirs;
  S.floor = true;
  halt(true);
  log({ type: 'info', t: S.clock, title: 'You took the floor', text: `Heard "${T.floor}" over the agent, so it stopped.` });
}

// The agent's turn is its own segment of the transcript, so its echo never joins the caller's words.
function playback(playing) {
  if (S.mode !== 'agent' || !T.ears) return;
  if (playing || !T.taken) T.ears.cut();
  T.heard = '';
  T.taken = false;
}

function streamHint() {
  $('stream_box').hidden = S.mode !== 'agent';
  $('stream_stt').disabled = S.running;
  $('stream_hint').textContent = chosen().stream ? 'Your speech streams to ElevenLabs while you talk and the reply streams back phrase by phrase. A turn whose live connection fails uses a full request.'
      : 'ElevenLabs receives each turn after Cuewise decides to reply, and the reply as one request.';
}

function fail(error) {
  S.agentError = error.message;
  log({ type: 'problem', t: S.clock, title: 'The agent could not answer', text: error.message });
  if (error.status === 400 && /\bkey\b/.test(error.message)) emit('settings', 'group_agent');
}

function needKeys() {
  if (T.warned) return;
  T.warned = true;
  log({ type: 'problem', t: S.clock, title: 'The agent has no keys yet',
    text: 'Add an ElevenLabs key and the key of the reply model you chose in Settings, under Agent.' });
  emit('settings', 'group_agent');
}

function quiet() {      // the agent's audio has ended or was stopped
  T.playing = null;
  emit('playing', false);
}

const compose = async (payload, signal) => readLead(await api(path('think'), { ...payload, stream: true }, signal));

function voiceStream(thought, synthesize, job) {
  const first = synthesize(thought.text);
  const rest = thought.next && thought.next().then(async full => {
    if (!full.text.startsWith(thought.text + ' ')) throw new Error('Inconsistent streamed reply.');
    const text = full.text.slice(thought.text.length).trim();
    return { full, response: await synthesize(text) };
  }).catch(error => ({ error }));
  return first.then(response => {
    if (!rest) return response;
    const body = new ReadableStream({
      async start(controller) {
        try {
          for await (const chunk of response.body) controller.enqueue(chunk);
          const tail = await rest;
          if (tail.error) throw tail.error;
          if (job.stop.signal.aborted) return;
          job.full = tail.full;
          if (T.playing?.job === job) extend(T.playing);
          for await (const chunk of tail.response.body) controller.enqueue(chunk);
          controller.close();
        } catch (error) { controller.error(error); }
      },
      cancel() { job.stop.abort(); },
    });
    return { body };
  });
}

function extend(playing) {
  const full = playing.job.full;
  const tail = full.text.slice(playing.text.length).trim();
  if (!tail) return;
  playing.text = full.text;
  log({ type: 'continuation', t: S.clock, text: tail, think_ms: full.ms, turn: playing.job.id });
}

// Plays the agent's voice (mono PCM16, 16 kHz) through the agent channel, which also feeds the model's playback
// reference, while the audio is still arriving. `about(first, start)` describes the reply from when its first audio
// arrived and when its first sound plays. Resolves to true once it is speaking.
function speak(response, text, about, job, voice = null) {
  const { ctx, agentGain } = S.audio, reader = response.body.getReader();
  const playing = { job, text: voice ? '' : text, voice, reader, sources: new Set(), seconds: 0, from: 0, next: 0, done: false };
  let held = new Uint8Array(0), first = 0, begun = null;
  const started = new Promise((resolve) => { begun = resolve; });
  const over = () => { if (playing.done && !playing.sources.size && T.playing === playing) quiet(); };
  const schedule = (bytes) => {
    const data = pcmFloats(bytes), buffer = ctx.createBuffer(1, data.length, 16000), source = ctx.createBufferSource();
    buffer.copyToChannel(data, 0);
    source.buffer = buffer;
    source.connect(agentGain);
    if (!playing.from) {
      playing.from = playing.next = ctx.currentTime + 0.03;
      T.playing = playing;
      S.agentError = null;
      emit('playing', true);
      if (voice) playing.text = voice.text;
      playing.line = log({ type: 'agent', t: S.clock, text: playing.text, ...about(first, performance.now() + 30) });
      if (job.full) extend(playing);
      begun(true);
    }
    const at = Math.max(playing.next, ctx.currentTime + 0.005);     // pieces follow each other without a gap
    source.onended = () => { playing.sources.delete(source); over(); };
    playing.sources.add(source);
    source.start(at);
    playing.next = at + buffer.duration;
    playing.seconds += buffer.duration;
  };
  (async () => {
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if ((!playing.from && T.job !== job) || !S.running || S.audio?.ctx !== ctx) { await reader.cancel(); return; }
        if (done || playing.done) break;
        first ||= performance.now();
        const joined = new Uint8Array(held.length + value.length);
        joined.set(held);
        joined.set(value, held.length);
        const whole = joined.length - (joined.length % 2);
        if (whole >= (playing.from ? 640 : 1600)) {       // 50 ms before the first sound, 20 ms after
          schedule(joined.subarray(0, whole));
          held = joined.slice(whole);
        } else {
          held = joined;
        }
      }
      if (held.length >= 2 && !playing.done && (T.job === job || T.playing === playing)) schedule(held);
      if (!playing.from && T.job === job) throw new Error('No playable audio was returned.');
    } catch (error) {
      if (error.name !== 'AbortError' && !playing.done) {
        log({ type: 'problem', t: S.clock, title: "The agent's voice broke off", text: error.message });
      }
    } finally {
      playing.done = true;
      over();
      begun(Boolean(playing.from));
    }
  })();
  return started;
}

// Stops the agent mid-sentence. When the caller did it, how much of the reply was heard is kept for the next answer.
function halt(byCaller) {
  const playing = T.playing;
  if (!playing) return;
  const heard = S.audio ? Math.max(0, S.audio.ctx.currentTime - playing.from) : 0;
  // The length of a reply that is still arriving is not known yet: about fifteen letters a second is assumed.
  const spoken = playing.voice ? playing.voice.text : playing.text;
  const length = playing.done ? playing.seconds : Math.max(playing.seconds, spoken.length / 15);
  playing.done = true;
  playing.job.stop.abort();
  playing.reader.cancel().catch(() => {});
  for (const source of playing.sources) {
    source.onended = null;
    try { source.stop(); } catch { /* it had already ended */ }
  }
  playing.sources.clear();
  if (byCaller && T.ears) {          // what they said over it starts their turn; the agent's echo before it does not
    T.floor ??= callerWords(T.heard, spoken) || null;
    T.ears.cut();
    T.taken = true;
  }
  quiet();
  if (!byCaller) return;
  const part = spoken.slice(0, Math.round(spoken.length * Math.min(1, heard / (length || 1))));
  T.cut = part.replace(/\s*\S*$/, '') || '(almost nothing)';
  amend(playing.line, `you cut it off after ${heard.toFixed(1)} s`, true);
}

function forget() {     // gives up the reply being prepared without a trace
  if (T.job) { T.job.stop.abort(); T.job.voice?.close(); }
  T.job = null;
  S.working = null;
}

// The caller spoke again before the agent had said anything: the reply is dropped and its turn is heard again later.
function drop(job) {
  forget();
  if (job.stage !== 'hear') post(path('undo'), { turn: job.id }).catch(() => {});
  T.carry = { first: job.first, input: job.input, heard: job.heard };
  S.stats.cutins += 1;
  log({ type: 'cancelled', t: S.clock, stage: job.stage, after_ms: Math.round(performance.now() - job.at) });
}

// The caller's words from the live connection, or null when this turn needs a full request: the connection missed
// it, or masking needs word times for exactly this turn's audio.
async function hearLive(job, settings, floor, signal) {
  if (!job.heard) return null;
  const [got, before] = await Promise.all([job.heard, job.carried ?? null]);
  if (!got || (job.carried && !before)) {
    if (T.ears?.reason) note('Live transcript unavailable', `${T.ears.reason}. That turn used a full request.`);
    return null;
  }
  if (!got.final) note('Turn went with its live text', `The final transcript came later than 800 ms (${T.ears?.state()}).`);
  const text = join(floor, before?.text, got.text);
  if (!settings.mask && !settings.pace || !text) return { text, ms: got.ms, seconds: got.samples / 16000, stream: true };
  // Masking reviews the service's final text of exactly this turn; anything else is heard again by a full request.
  if (job.first !== job.last || floor || before || !got.final) return null;
  try {
    const reviewed = await post(path('hear'), { first: job.first, last: job.last, samples: got.samples,
      committed: { text: got.text, words: got.words, entities: got.entities }, mask: settings.mask || undefined,
      pace: settings.pace }, signal);
    return { ...reviewed, ms: got.ms, stream: true };
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    return null;
  }
}

// The reply streams from the model into the voice connection, and the voice plays while the rest is written.
async function streamed(job, e, heard, voice, ask, sttWait) {
  const mine = () => T.job === job, thinkAt = performance.now();
  let firstAt = null;
  job.voice = voice;
  const reply = (async () => {
    const response = await api(path('think'), { ...ask, stream: true, deltas: true }, job.stop.signal);
    return readReply(response, (delta) => {
      firstAt ??= performance.now();
      if (mine()) voice.say(delta);
    });
  })();
  reply.then((full) => {
    voice.end();
    if (!mine()) return;
    T.cut = null;
    job.full = { text: voice.text, ms: full.ms };
    if (T.playing?.job === job) extend(T.playing);
  }, () => voice.close());
  job.stage = 'speak';
  S.working = 'Speaking…';
  const playing = speak({ body: voice.body }, '', (first, start) => {
    S.stats.answer = e.decision_ms + start - job.at;
    S.audio.metrics.playback.push(S.stats.answer);
    return { turn: job.id, streamed: true, response_ms: S.stats.answer, waited_ms: e.waited_ms,
      processing_ms: e.processing_ms, decision_ms: e.decision_ms, hear_ms: heard.ms, stt_wait_ms: sttWait,
      streaming: Boolean(heard.stream), first_ms: firstAt ? Math.round(firstAt - thinkAt) : undefined,
      think_ms: job.full?.ms, speak_ms: voice.sentAt && voice.firstAt ? Math.round(voice.firstAt - voice.sentAt) : undefined,
      buffered_ms: start - first, speed: voice.speed };
  }, job, voice);
  await Promise.all([playing, reply]);
}

// One spoken answer to the caller turn that the model just closed.
async function answer(e) {
  const settings = chosen(), heard = T.ears?.take() ?? null, old = T.job;
  const sid = S.sid, turn = T.latest = e.turn;
  const current = () => S.running && S.sid === sid && T.latest === turn;
  const full = (first, last, signal) => post(path('hear'), { first, last, stt_model: settings.stt_model || undefined,
    language: settings.language || undefined, mask: settings.mask || undefined, pace: settings.pace || undefined }, signal);
  if (old?.resumed && !T.playing && !old.greeting) {   // a sound while a reply was on its way: words, or a noise?
    let got = await heard;
    try { got ??= current() ? await full(turn, turn) : null; } catch (error) { return current() && fail(error); }
    if (!current()) return;
    if (!got.text.trim()) {
      if (T.job === old) old.resumed = false;
      return log({ type: 'info', t: S.clock, title: 'Ignored a sound without words', text: 'The pending reply continues.' });
    }
    if (T.playing?.job === old) halt(true);
    else if (T.job === old) drop(old);
  }
  if (T.job && T.job.greeting) log({ type: 'info', t: S.clock, title: 'Greeting skipped', text: 'You spoke before it was ready.' });
  forget();
  const carry = T.carry, floor = T.floor;
  const job = { id: ++T.count, first: carry?.input ? e.turn : (carry?.first ?? e.turn), prefix: carry?.input, last: e.turn,
    stop: new AbortController(), stage: 'hear', at: performance.now(), heard,
    carried: carry?.input ? null : carry?.heard };
  const mine = () => T.job === job, signal = job.stop.signal;
  T.carry = T.floor = null;
  T.job = job;
  try {
    S.working = 'Hearing you…';
    let heard = await hearLive(job, settings, floor, signal);
    if (!mine()) return;
    heard ??= await full(job.first, job.last, signal);
    if (!mine()) return;
    if (!heard.text && !job.prefix) {
      log({ type: 'info', t: S.clock, title: 'No words in that turn', text: 'The agent stays quiet.' });
      return;
    }
    // With masking on, the record keeps the masked words only. The audio rides along without being part of what Copy copies.
    const sttWait = performance.now() - job.at;
    const masked = heard.kept, line = { type: 'you', t: S.clock, text: masked ? masked.text : heard.text, seconds: heard.seconds,
      hear_ms: heard.ms, streaming: Boolean(heard.stream), masked: masked ? { muted: masked.muted, bleeped: masked.bleeped, withheld: masked.withheld, masks: masked.masks } : undefined };
    if (masked && masked.recording) Object.defineProperty(line, 'recording', { value: masked.recording });
    log(line);
    job.stage = 'think';
    S.working = 'Thinking…';
    job.input = [job.prefix, masked && settings.hideMasked ? masked.text : heard.text].filter(Boolean).join(' ');
    T.speed = heard.pace?.tts_speed ?? T.speed;
    const ask = { turn: job.id, text: job.input, provider: settings.provider, model: settings.model || undefined,
      location: settings.location || undefined, prompt: settings.prompt || undefined, interrupted: T.cut || undefined };
    const voice = await liveVoice(settings);
    if (!mine()) return voice?.close();
    if (voice) return await streamed(job, e, heard, voice, ask, sttWait);
    const thought = await compose(ask, signal);
    if (!mine()) return;
    T.cut = null;
    job.stage = 'speak';
    S.working = 'Finding the voice…';
    const asked = performance.now(), speed = settings.pace && heard.pace ? heard.pace.tts_speed : undefined;
    const response = await voiceStream(thought, text => api(path('speak'), { text, voice: settings.voice || undefined,
      tts_model: settings.tts_model || undefined, speed }, signal), job);
    if (!mine() || !S.running) return;
    await speak(response, thought.text, (first, start) => {
      S.stats.answer = e.decision_ms + start - job.at;
      S.audio.metrics.playback.push(S.stats.answer);
      return { turn: job.id, pipelined: Boolean(thought.next), response_ms: S.stats.answer, waited_ms: e.waited_ms, processing_ms: e.processing_ms, decision_ms: e.decision_ms,
        hear_ms: heard.ms, stt_wait_ms: sttWait, streaming: Boolean(heard.stream), first_ms: thought.first_ms ?? undefined,
        think_ms: thought.ms, speak_ms: first - asked, buffered_ms: start - first, speed };
    }, job);
  } catch (error) {
    job.stop.abort();
    if (error.name !== 'AbortError' && mine()) {
      if (job.stage !== 'hear') post(path('undo'), { turn: job.id }).catch(() => {});
      fail(error);
    }
  } finally {
    if (mine()) {
      T.job = null;
      S.working = null;
    }
  }
}

// The agent opens the call, so there is something to talk over straight away.
async function greet() {
  const settings = chosen();
  if (!settings.greet || !settings.greeting) return;
  const job = { greeting: true, stop: new AbortController() };
  T.job = job;
  S.working = 'Finding the voice…';
  try {
    const asked = performance.now();
    const response = await api(path('speak'), { text: settings.greeting, voice: settings.voice || undefined,
      tts_model: settings.tts_model || undefined, opening: true }, job.stop.signal);
    if (T.job === job && S.running) await speak(response, settings.greeting, (first) => ({ opening: true, speak_ms: first - asked }), job);
  } catch (error) {
    if (error.name !== 'AbortError' && T.job === job) fail(error);
  } finally {
    if (T.job === job) {
      T.job = null;
      S.working = null;
    }
  }
}

// A new conversation: the agent forgets the last one, opens its live connections and, with its keys, says hello.
async function begin() {
  T.carry = null;
  T.cut = null;
  T.floor = null;
  T.warned = false;
  T.noted.clear();
  closeLive();
  T.tokens = null;
  streamHint();
  if (S.mode !== 'agent' || !S.running) return;
  if (!ready()) return needKeys();
  const s = chosen();
  if (s.stream) {
    T.tokens = { stt: new Tokens(S.sid, 'stt'), tts: new Tokens(S.sid, 'tts') };
    post(path('warm'), { provider: s.provider, location: s.location || undefined }).catch(() => {});
    listen();
  }
  greet();
}

function onEvent(e) {
  if (S.mode !== 'agent') return;
  if (e.type === 'speech_start' && !e.during_playback) {
    if (T.job?.greeting && !S.audio?.guard) forget();
    if (T.job && !T.playing && !T.job.greeting) T.job.resumed = true;
    prepareVoice();
  }
  if (e.type === 'reply') {
    ready() ? answer(e) : needKeys();
  } else if (e.type === 'interrupt' && T.playing) {
    if (chosen().autoStop) halt(true);
    else log({ type: 'info', t: S.clock, title: 'The agent keeps talking', text: 'Stopping on an interruption is switched off in Settings.' });
  }
}

function setMode(mode, quietly) {
  if (!quietly && (S.mode === mode || S.starting)) return;
  if (S.running) emit('stop');
  S.mode = mode;
  streamHint();
  $('mode_observe').setAttribute('aria-pressed', String(mode === 'observe'));
  $('mode_agent').setAttribute('aria-pressed', String(mode === 'agent'));
  if (quietly) return;
  if (mode === 'observe') {
    forget();
    halt(false);
  } else if (!ready()) {
    emit('settings', 'group_agent');
    toast(keyHint());
  }
}

export function initTalk() {
  $('mode_observe').onclick = () => setMode('observe');
  $('mode_agent').onclick = () => setMode('agent');
  // A previous visit must never silently enable microphone uploads.
  setMode('observe', true);
  for (const id of ['mask', 'pace', 'stream_stt', 'stt_language', 'mask_model', 'mask_detect', 'tts_model']) {
    $(id).addEventListener('change', () => {
      if (S.running && S.mode === 'agent') emit('stop');
      streamHint();
    });
  }
  on('packet', (packet) => {      // far sounds reach Cuewise but not speech-to-text
    if (S.mode === 'agent') T.ears?.push(packet.pass === false ? new Int16Array(packet.mic.length) : packet.mic);
  });
  on('event', onEvent);
  on('playing', playback);
  on('started', () => { if (S.mode === 'agent') begin(); });
  on('stopped', () => { closeLive(); T.tokens = null; forget(); halt(false); $('stream_stt').disabled = false; });
  on('session', () => {       // the settings changed mid-call: turn numbers start again on the server
    if (T.job && !T.job.greeting) forget();
    T.carry = null;
    if (S.mode === 'agent' && S.running && T.tokens) {
      closeLive();
      T.tokens = { stt: new Tokens(S.sid, 'stt'), tts: new Tokens(S.sid, 'tts') };
      listen();
    }
  });
  on('volume', (value) => { if (S.audio) S.audio.agentGain.gain.value = value; });
  on('recording', playAlone);
}
