// Agent mode: Pipecat runs the call on this computer and Cuewise takes its turns there. The page sends the microphone
// with the agent's own playback, gets back the model's reads for each batch, and plays the agent's voice.
import { S, post, emit, showError } from './core.js';
import { log } from './view.js';

const RATE = 16000;
const LEAD = 0.04;        // seconds of agent audio held back, so the next piece arrives before this one ends
const ANSWER_MS = 5000;   // a batch with no reads by then means the engine stopped

export const engineSettings = (agent) => ({ provider: agent.provider, model: agent.model, location: agent.location,
  voice: agent.voice, prompt: agent.prompt, tts_model: agent.tts_model, language: agent.language,
  greeting: agent.greet ? agent.greeting : '', interruptions: agent.autoStop, pace: agent.pace });

export async function connect(a, agent) {
  const { url } = await post(`/api/agent/pipecat?sid=${S.sid}`, engineSettings(agent));
  const socket = new WebSocket(url);
  socket.binaryType = 'arraybuffer';
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = () => reject(new Error('The page could not connect to the Pipecat engine.'));
  });
  const call = { socket, a, playAt: 0, sources: new Set(), closing: false, waiting: [] };
  socket.onmessage = (message) => (typeof message.data === 'string' ? onMessage(call, JSON.parse(message.data))
    : play(call, new Uint8Array(message.data)));
  socket.onclose = () => {
    for (const waiting of call.waiting.splice(0)) waiting.reject(new Error('the Pipecat engine closed the connection'));
    if (!call.closing && S.engine === call) {
      showError('The Pipecat engine ended the call. The server log says why.');
      emit('stop');
    }
  };
  return call;
}

// One batch of records out; the answer is the engine's reads for exactly those packets. The engine answers in order.
export function request(call, body) {
  return new Promise((resolve, reject) => {
    if (call.socket.readyState !== WebSocket.OPEN) return reject(new Error('the Pipecat engine is not connected'));
    const timer = setTimeout(() => reject(new Error('the Pipecat engine stopped answering')), ANSWER_MS);
    call.waiting.push({ resolve: (out) => { clearTimeout(timer); resolve(out); },
      reject: (error) => { clearTimeout(timer); reject(error); } });
    call.socket.send(body);
    return undefined;
  });
}

export function close(call) {
  call.closing = true;
  flush(call);
  call.socket.close();
}

function floats(bytes) {
  const pcm = new Int16Array(bytes.slice(0, bytes.length - (bytes.length % 2)).buffer), out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32768;
  return out;
}

// The agent counts as playing from its first scheduled piece until the last one ends: that flag goes to Cuewise with
// every packet, next to the audio itself.
function play(call, bytes) {
  const { ctx, agentGain } = call.a, data = floats(bytes);
  if (!data.length) return;
  const buffer = ctx.createBuffer(1, data.length, RATE), source = ctx.createBufferSource();
  buffer.copyToChannel(data, 0);
  source.buffer = buffer;
  source.connect(agentGain);
  const at = Math.max(ctx.currentTime + LEAD, call.playAt);
  source.start(at);
  call.playAt = at + buffer.duration;
  if (!call.sources.size) emit('playing', true);
  call.sources.add(source);
  source.onended = () => {
    call.sources.delete(source);
    if (!call.sources.size) emit('playing', false);
  };
}

function flush(call) {
  const playing = call.sources.size > 0;
  for (const source of call.sources) {
    source.onended = null;
    try { source.stop(); } catch { /* it had already ended */ }
  }
  call.sources.clear();
  call.playAt = 0;
  if (playing) emit('playing', false);
}

function onMessage(call, e) {
  if (e.type === 'reads') return call.waiting.shift()?.resolve(e);
  if (e.type === 'stop_audio') return flush(call);
  e.t = S.clock;
  if (e.type === 'engine') {
    return log({ type: 'info', t: e.t, title: 'Pipecat runs this call',
      text: `Cuewise takes the turns (${e.detector}${e.room_filter ? ', room filter before speech-to-text' : ''}) · ${e.stt} · ${e.llm} · ${e.tts}` });
  }
  if (e.type === 'agent' && typeof e.response_ms === 'number') {
    call.a.metrics.playback.push(e.response_ms);
    S.stats.answer = e.response_ms;
  }
  if (e.type === 'problem') S.agentError = e.text;
  return log(e);
}
