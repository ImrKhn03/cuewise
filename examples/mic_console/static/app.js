// The test call. Microphone packets go to the local server, and the events it sends back drive the whole page.
import { $, esc, S, fresh, on, emit, api, post, ms, showError, clearError, toast } from './core.js';
import { initView, log, showCue } from './view.js';
import { initSettings, loadAgent, payload, fill, problem, input, agent, devices, ready, keyHint, consoleModels } from './settings.js';
import { initTalk } from './talk.js';
import { RoomGuard } from './realtime.js';
import { initControls, enhance } from './controls.js';

const RECORD = 2049;      // one flag byte, 512 samples of the caller, 512 samples of the agent's playback
const BATCH = 16;         // packets in one request at most
const WAITING = 160;      // packets kept when the server falls behind: about five seconds
const SOON = 2000;        // speaking again this soon after a reply counts as a possible cut-in
let wake = null, opened = Promise.resolve();

function flash(state, title, detail) {
  S.flash = { until: performance.now() + 1600, view: [state, title, detail] };
}

// Sends what "What happened" showed since the last time to the call's log file on the server.
async function saveLog() {
  if (!S.sid || !S.outbox.length) return;
  const sid = S.sid, batch = S.outbox.splice(0, 300);
  await post(`/api/log?sid=${sid}`, { entries: batch }).catch(() => {});
}

// Opens a test call on the server with the settings on the page. Requests run one at a time, in order.
function openSession(defaults = false, preview = false) {
  const run = async () => {
    await saveLog();          // the last call's lines go to its own file
    const info = await post(preview ? '/api/preview' : '/api/session', { ...payload(defaults), agent: S.mode === 'agent' });
    S.info = info;
    $('loaded_model').textContent = info.model.label;
    $('loaded_model').title = 'Loaded file ' + info.model.sha256;
    S.sid = info.sid;
    $('start').disabled = false;
    S.base = S.clock;       // the server's clock starts again; the page's keeps going
    S.pause = null;
    S.over = null;
    S.replied = null;
    S.stats.speaking = false;
    fill(info, defaults);
    emit('session', info);
    return info;
  };
  opened = opened.then(run, run);
  return opened;
}

function onEvent(e) {
  const st = S.stats, cue = e.cue;
  for (const key of ['t', 'ended_ms', 'onset_ms']) if (e[key] !== undefined) e[key] += S.base;
  const guard = S.audio.guard;
  if (guard) {
    if (e.type === 'interrupt' && !guard.overlap) {
      if (S.over) S.over.reason = 'too little nearby speech';
      log({ type: 'info', t: e.t, title: 'Kept playing after a brief sound', text: 'Room filter overrode the stop request.' });
      return;
    }
    if (e.type === 'reply') {
      e.foreground = guard.speech;
      guard.resetTurn();
      if (!e.foreground) {
        S.pause = null;
        log({ type: 'info', t: e.t, title: 'Ignored a far or brief sound', text: `Your voice measures about ${Math.round(guard.voice)} dB at the microphone and this sound stayed under ${Math.round(guard.threshold)} dB. Any pending answer continues. Switch off "Filter faint room sounds" in Settings if your own speech is ignored.` });
        return;
      }
    }
  }
  switch (e.type) {
    case 'speech_start':
      st.voiced = true;
      S.spokeAt = e.t;
      S.pause = null;
      S.flash = null;
      if (e.during_playback) S.over = { reason: null, stopped: false };
      break;
    case 'speech_end':
      if (!e.during_playback) S.pause = { ended: e.ended_ms, deadline: null };
      break;
    case 'pause_read':
      st.reads += 1;
      st.inference = cue.inference_ms;
      S.audio.metrics.model.push(st.inference);
      if (S.pause) S.pause.deadline = cue.reply_after_ms ?? null;
      S.marks.push({ t: e.t, kind: 'read', y: cue.end_of_turn ?? 0 });
      showCue(e);
      break;
    case 'overlap_read':
      st.reads += 1;
      st.inference = cue.inference_ms;
      S.audio.metrics.model.push(st.inference);
      if (S.over) S.over.reason = e.reason;
      S.marks.push({ t: e.t, kind: 'read', y: cue.barge_in ?? 0 });
      showCue(e);
      break;
    case 'reply':
      st.replies += 1;
      S.audio.metrics.decision.push(e.decision_ms);
      st.waited = e.waited_ms;
      S.pause = null;
      S.replied = e.t;
      S.marks.push({ t: e.t, kind: 'reply' });
      flash('reply', 'Reply now', `after ${ms(e.waited_ms)} of silence`);
      break;
    case 'resumed':
      st.held += 1;
      break;
    case 'interrupt':
      st.interrupts += 1;
      if (S.over) S.over.stopped = true;
      S.marks.push({ t: e.t, kind: 'stop' });
      flash('stop', 'You interrupted', `caught ${ms(e.after_ms)} after you started`);
      break;
    case 'agent_start':
      S.replied = null;
      break;
    case 'agent_end':
      S.over = null;
      break;
    default:
  }
  log(e);
  // Two things the server does not say in so many words.
  if (e.type === 'speech_start' && !e.during_playback && S.replied !== null) {
    const after = e.t - S.replied;
    S.replied = null;
    if (S.mode !== 'agent' && after <= SOON) {     // in agent mode the dropped reply says the same
      st.cutins += 1;
      log({ type: 'early', t: e.t, after_ms: after });
    }
  }
  if (e.type === 'speech_end' && e.during_playback && S.over) {
    if (!S.over.stopped) {
      log({ type: 'ignored', t: e.t, text: S.over.reason ? `The model judged it as: ${S.over.reason}.`
        : 'It ended before the model was asked, half a second in.' });
    }
    S.over = null;
  }
  emit('event', e);
}

function onPacket(packet) {
  if (!S.running) return;
  const st = S.stats;
  S.audio.guard?.filter(packet);
  let energy = 0;
  for (let i = 0; i < packet.mic.length; i++) energy += packet.mic[i] * packet.mic[i];
  st.level = 10 * Math.log10(energy / packet.mic.length / 32768 ** 2 + 1e-10);
  st.peak = Math.max(st.peak, st.level);
  st.packets += 1;
  st.last = performance.now();
  if (S.queue.length >= WAITING) {
    showError('Audio fell behind by five seconds. Stopped to avoid measuring a broken timeline.');
    stop();
    return;
  }
  S.queue.push(packet);
  if (wake) wake();
}

// Sends what the microphone produced since the last answer, and applies the answer.
async function pump() {
  const audio = S.audio;
  while (S.running && S.audio === audio) {
    if (!S.queue.length) {
      await new Promise((resolve) => { wake = resolve; });
      continue;
    }
    const batch = S.queue.splice(0, BATCH), body = new Uint8Array(batch.length * RECORD), sid = S.sid, sent = performance.now();
    batch.forEach((packet, i) => {
      body[i * RECORD] = (packet.playing ? 1 : 0) | (S.floor && !packet.playing ? 2 : 0);   // 2: the caller took the floor
      if (packet.veto && S.info.supports_veto) body[i * RECORD] |= 4;
      if (S.floor && !packet.playing) S.floor = false;
      body.set(new Uint8Array(packet.mic.buffer), i * RECORD + 1);
      body.set(new Uint8Array(packet.ref.buffer), i * RECORD + 1025);
    });
    try {
      const out = await (await api(`/api/audio?sid=${sid}`, body)).json();
      if (sid !== S.sid || S.audio !== audio) continue;       // the call was reopened meanwhile: this answer is stale
      S.stats.trip = performance.now() - sent;
      const events = [...out.events];
      if (out.frames.length !== batch.length) throw new Error('Capture and detector clocks diverged');
      const filtered = S.info.model.skills.includes('noise_suppression');
      if (filtered && S.mode === 'agent') {
        if (!out.filtered) throw new Error('Missing filtered speech');
        const pcm = Uint8Array.from(atob(out.filtered), c => c.charCodeAt(0));
        if (pcm.length !== batch.length * 1024) throw new Error('Filtered audio lost alignment');
        batch.forEach((packet, i) => { packet.mic = new Int16Array(pcm.buffer, i * 1024, 512); });
      }
      for (const [i, frame] of out.frames.entries()) {
        const packet = batch[i];
        if (packet.playing && !audio.wasPlaying) audio.guard?.resetTurn();
        audio.wasPlaying = packet.playing;
        audio.guard?.observe(packet.near);
        emit('packet', packet);
        while (events.length && events[0].t <= frame[0]) {
          const event = events.shift();
          // Compare audio clock to audio clock. Includes packet queuing and inference.
          const lag = Math.max(0, (audio.ctx.currentTime - packet.endTime) * 1000 + frame[0] - event.t);
          if (event.type === 'reply' || event.type === 'interrupt') {
            event.processing_ms = Math.round(lag);
            event.decision_ms = event.processing_ms + (event.waited_ms ?? event.after_ms);
          }
          S.clock = frame[0] + S.base;
          onEvent(event);
        }
        frame[0] += S.base;
        S.clock = frame[0];
        S.stats.speaking = frame[3];
        S.frames.push(frame);
      }
      if (events.length) throw new Error("Decision outside its audio packet");
    } catch (error) {
      if (sid !== S.sid || S.audio !== audio) continue;
      showError(`The test call stopped: ${error.message}`);
      stop();
    }
  }
}

function setPlaying(playing) {
  S.playing = playing;
  if (S.audio) S.audio.node.port.postMessage({ playing });
}

// The test voice: a sentence in this computer's own voice, fed into the caller's channel in place of a microphone.
async function saySample() {
  const a = S.audio, text = input().text;
  if (!a || !text) return;
  const sound = await a.ctx.decodeAudioData(await (await api('/api/voice', { text })).arrayBuffer());
  if (S.audio !== a) return;
  if (a.sample) a.sample.stop();
  const source = a.ctx.createBufferSource(), monitor = a.ctx.createGain();
  source.buffer = sound;
  source.connect(a.node, 0, 0);
  monitor.gain.value = 0.5;       // so you hear what the model hears
  source.connect(monitor).connect(a.ctx.destination);
  source.start(a.ctx.currentTime + 0.3);
  a.sample = source;
}

async function connectInput() {
  const a = S.audio, choice = input();
  if (a.mic) a.mic.disconnect();
  if (a.stream) a.stream.getTracks().forEach((track) => track.stop());
  if (a.sample) a.sample.stop();
  a.mic = a.stream = a.sample = null;
  $('again').hidden = choice.source !== 'sample';
  // In agent mode the agent greets first, so the test voice waits for its button.
  if (choice.source === 'sample') return S.mode === 'agent' && agent().greet ? undefined : saySample();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error('This browser gives the page no microphone. Open it as http://localhost:8787, or use the test voice in Settings.');
  }
  try {
    a.stream = await navigator.mediaDevices.getUserMedia({ audio: { deviceId: choice.device ? { exact: choice.device } : undefined,
      channelCount: 1, echoCancellation: choice.aec, noiseSuppression: choice.ns, autoGainControl: choice.agc } });
  } catch (error) {
    const why = { NotAllowedError: 'The browser blocked the microphone. Allow it for this page in the address bar',
      NotFoundError: 'No microphone was found', OverconstrainedError: 'That microphone is not connected any more' }[error.name];
    throw new Error(`${why || `The microphone could not be opened (${error.message})`}, or use the test voice in Settings › Microphone.`);
  }
  if (S.audio !== a) return a.stream.getTracks().forEach((track) => track.stop());
  a.mic = a.ctx.createMediaStreamSource(a.stream);
  a.mic.connect(a.node, 0, 0);
  devices((await navigator.mediaDevices.enumerateDevices()).filter((device) => device.kind === 'audioinput'));
  return undefined;
}

function show(running) {
  $('start').setAttribute('aria-pressed', String(running));
  $('start').setAttribute('aria-label', running ? 'Stop listening' : 'Start listening');
  $('start_icon').setAttribute('href', running ? '#i-stop' : '#i-mic');
}

async function start() {
  if (S.running || S.starting || !S.info) return;
  if (S.server === 'connecting') return;
  if (S.mode === 'agent' && !ready()) { emit('settings', 'group_agent'); toast(keyHint()); return; }
  S.starting = true;
  clearError();
  let a = null;
  try {
    S.clock = 0;
    await openSession(!S.info);
    S.agentError = null;
    const ctx = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' });
    a = S.audio = { ctx, node: null, agentGain: ctx.createGain(), mic: null, stream: null, sample: null };
    if (S.mode === 'agent' && input().source !== 'sample' && $('room_guard').checked) a.guard = new RoomGuard();
    if (ctx.sampleRate !== 16000) throw new Error('This browser cannot record at 16 kHz. Use a current Chrome, Edge, Firefox or Safari.');
    await ctx.audioWorklet.addModule('capture-worklet.js');
    a.node = new AudioWorkletNode(ctx, 'capture', { numberOfInputs: 2, numberOfOutputs: 1, channelCount: 1, channelCountMode: 'explicit' });
    const silent = ctx.createGain();
    silent.gain.value = 0;                                // the capture node only runs while it leads somewhere
    a.node.connect(silent).connect(ctx.destination);
    a.agentGain.gain.value = agent().volume;
    a.agentGain.connect(ctx.destination);                 // what you hear,
    a.agentGain.connect(a.node, 0, 1);                    // and what the model is told the agent is saying
    a.node.port.onmessage = (event) => { if (S.audio === a) onPacket(event.data); };
    S.stats = fresh();
    a.metrics = { model: [], decision: [], playback: [] };
    S.frames = [];
    S.marks = [];
    S.queue = [];
    S.playing = false;
    S.working = null;
    await connectInput();
    await ctx.resume();
    if (S.audio !== a) return;
    S.running = true;       // packets count from here
    const setup = agent(), choice = input();
    log({ type: 'call', t: 0, ...(S.mode === 'agent' ? { provider: setup.provider, llm_model: setup.model,
      stt_model: setup.stream ? 'scribe_v2_realtime' : setup.stt_model, tts_model: setup.tts_model,
      masked: Boolean(setup.mask), auto_stop: setup.autoStop, word_stop: setup.wordStop } : {}),
      mic: { echo_cancellation: choice.aec, noise_suppression: choice.ns, auto_gain: choice.agc, room_guard: Boolean(a.guard) }, text: `${S.info.model.label} · ${S.mode === 'agent' ? 'agent mode' : 'observe mode'} · ${S.info.detector}` });
    show(true);
    pump();
    emit('started');
  } catch (error) {
    stop();
    showError(error.message);
  } finally {
    S.starting = false;
  }
}

function summarize(a) {
  const summary = {}, parts = [];
  for (const [name, values] of Object.entries(a.metrics)) {
    if (!values.length) continue;
    values.sort((x, y) => x - y);
    const n = values.length;
    const median = Math.round((values[(n-1) >> 1] + values[n >> 1]) / 2);
    const p95 = n >= 20 ? Math.round(values[Math.ceil(n * 0.95) - 1]) : null;
    summary[name] = { n, median, p95 };
    parts.push(name + ' ' + median + ' ms' + (p95 === null ? '' : ' / p95 ' + p95 + ' ms') + ' (n=' + n + ')');
  }
  if (parts.length) log({ type: 'info', title: 'Call medians', t: S.clock, text: parts.join(' · '), summary });
}

function stop() {
  const a = S.audio;
  if (a?.metrics && S.running) summarize(a);
  const sid = S.sid;
  if (sid) {
    void saveLog();
    S.sid = null;
    post('/api/close?sid=' + sid, {}).catch(() => {});
  }
  if (!a) return;
  emit('stopped');        // while the audio still exists, so a reply in progress can be cut cleanly
  S.running = false;
  S.audio = null;
  S.playing = false;
  S.working = null;
  S.pause = null;
  S.flash = null;
  S.queue = [];
  if (wake) wake();
  if (a.stream) a.stream.getTracks().forEach((track) => track.stop());
  if (a.sample) a.sample.stop();
  a.ctx.close();
  $('again').hidden = true;
  show(false);
}

async function boot() {
  initView();
  $('start').disabled = true;
  on('stop', stop);
  window.addEventListener('pagehide', () => {
    if (S.sid) {
      if (S.outbox.length) navigator.sendBeacon('/api/log?sid=' + S.sid, JSON.stringify({ entries: S.outbox.splice(0, 300) }));
      navigator.sendBeacon('/api/close?sid=' + S.sid, '{}');
      S.sid = null;
    }
    stop();
  });
  initSettings();
  initControls();
  enhance();
  setInterval(saveLog, 1000);
  on('playing', setPlaying);
  on('apply', async (defaults) => {
    try {
      if (S.starting) return;
      const running = S.running;
      if (running) stop();
      await openSession(defaults, true);
      clearError();
      toast(running ? 'Settings applied. Press start for a new call.' : defaults ? 'Model defaults loaded' : 'Applied');
    } catch (error) {
      if (!problem(error.message)) showError(error.message);
    }
  });
  on('input', () => { if (S.running) { stop(); toast('Input changed. Press start for a new call.'); } });
  $('start').onclick = () => (S.running ? stop() : start());
  $('again').onclick = () => saySample().catch((error) => showError(error.message));
  try {
    const models = await (await api('/api/models')).json();
    if (!models.length) throw new Error('No model file was found under runs/. Build or download one first.');
    const { listed, first } = consoleModels(models, new URLSearchParams(location.search).get('preview'));
    $('model').innerHTML = listed.map((model) => `<option value="${esc(model.id)}">${esc(model.label)}</option>`).join('');
    $('model').value = first;
    await loadAgent();
    initTalk();
    await openSession(true, true);        // preview only, never starts a call from a link
  } catch (error) {
    showError(error.message);
  }
}

boot();
