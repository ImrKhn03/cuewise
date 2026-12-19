// The agent's voice as one live connection per reply (ElevenLabs stream-input, the connection Pipecat uses): the
// reply goes in phrase by phrase while it is still being written, and audio comes back as it is made.
const TTS = 'wss://api.elevenlabs.io/v1/text-to-speech/';
const VOICE = 'JBFqnCBsd6RMkjVDRZzb';
// ElevenLabs does not serve its v3 and v4 voices on this connection; Pipecat refuses them for the same reason.
export const LIVE_VOICE = (model) => !/^eleven_v[34]/.test(model || '');

// The end of the first phrase worth saying on its own: a sentence, or a clause of four words or more.
function phrase(text, first) {
  const end = text.match(/^[\s\S]*?[.!?。！？।;:](?=\s)/) || (first && text.match(/^(?:\S+\s+){3,}?\S+,(?=\s)/));
  return end ? end[0].length : 0;
}

export class Voice {
  constructor(tokens, settings = {}) {
    this.text = '';          // everything the reply has said so far
    this.held = '';          // written but not yet sent
    this.sentAt = null;      // when the first phrase went out
    this.firstAt = null;     // when its first audio arrived
    this.outbox = [];        // phrases written before the connection was open
    this.body = new ReadableStream({ start: (c) => { this.out = c; }, cancel: () => this.close() });
    this.opened = this.open(tokens, settings);
    this.opened.catch(() => {});
  }

  async open(tokens, s) {
    const token = await tokens.take();
    const q = new URLSearchParams({ model_id: s.tts_model || 'eleven_flash_v2_5', output_format: 'pcm_16000',
      auto_mode: 'true', inactivity_timeout: '180', single_use_token: token });
    const socket = this.socket = new WebSocket(TTS + encodeURIComponent(s.voice || VOICE) + '/stream-input?' + q);
    await new Promise((resolve, reject) => {
      socket.onopen = resolve;
      socket.onclose = (e) => reject(new Error(`voice connection refused (${e.code}${e.reason ? ': ' + e.reason : ''})`));
    });
    socket.onclose = (e) => this.ended(e);
    socket.onmessage = ({ data }) => this.receive(data);
    socket.send(JSON.stringify({ text: ' ', ...(s.speed ? { voice_settings: { speed: s.speed } } : {}) }));
    for (const text of this.outbox.splice(0)) this.send(text);
    if (this.ending) this.end();
  }

  // Text as the reply model writes it. Whole phrases go out at once; the voice service starts on each.
  say(delta) {
    this.text += delta;
    this.held += delta;
    for (let cut; (cut = phrase(this.held, !this.sentAt));) {
      this.send(this.held.slice(0, cut));
      this.held = this.held.slice(cut).replace(/^\s+/, '');
    }
  }

  send(text) {
    if (!text.trim()) return;
    if (this.socket?.readyState !== WebSocket.OPEN) return this.outbox.push(text);
    this.sentAt ??= performance.now();
    this.socket.send(JSON.stringify({ text: text.trim() + ' ' }));
  }

  // The reply is complete: say what is left, then let the connection close once the last audio is made.
  end() {
    this.send(this.held);
    this.held = '';
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({ text: '' }));
    else this.ending = true;
  }

  receive(data) {
    let msg;
    try { msg = JSON.parse(data); } catch { return; }
    if (msg.audio) {
      this.firstAt ??= performance.now();
      try { this.out.enqueue(Uint8Array.from(atob(msg.audio), (c) => c.charCodeAt(0))); } catch { /* playback stopped */ }
    }
    if (msg.isFinal) this.finish();
    else if (msg.error || msg.message_type === 'error') this.ended({ code: 0, reason: msg.error || msg.message });
  }

  ended(e) {
    if (this.done) return;
    if (this.firstAt) return this.finish();
    this.done = true;
    try { this.out.error(new Error(`voice connection ended (${e.code}${e.reason ? ': ' + e.reason : ''})`)); } catch { /* read already */ }
  }

  finish() {
    if (this.done) return;
    this.done = true;
    try { this.out.close(); } catch { /* cancelled */ }
    this.socket?.close();
  }

  close() {
    this.done = true;
    try { this.socket?.close(); } catch { /* never opened */ }
  }
}

// The reply as the server streams it: one row per piece of text, then the whole reply. A server that could not
// stream answers with the whole reply at once.
export async function readReply(response, onDelta) {
  if (!response.headers.get('content-type')?.includes('ndjson')) {
    const whole = await response.json();
    onDelta(whole.text);
    return whole;
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  for (let pending = '';;) {
    const { value, done } = await reader.read();
    if (done) throw new Error('Reply generation ended early.');
    pending += value;
    for (let at; (at = pending.indexOf('\n')) >= 0;) {
      const row = JSON.parse(pending.slice(0, at));
      pending = pending.slice(at + 1);
      if (row.delta === undefined) return row;
      onDelta(row.delta);
    }
  }
}

// The plain path's reply: its first sentence as soon as it is written, then `next()` for the whole reply.
export async function readLead(response) {
  if (!response.headers.get('content-type')?.includes('ndjson')) return response.json();
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = '';
  async function next() {
    while (!pending.includes('\n')) {
      const { value, done } = await reader.read();
      if (done) throw new Error('Reply generation ended early.');
      pending += value;
    }
    const at = pending.indexOf('\n'), row = JSON.parse(pending.slice(0, at));
    pending = pending.slice(at + 1);
    return row;
  }
  return { ...await next(), next };
}

export function pcmFloats(bytes) {     // mono PCM16 bytes as the numbers the browser plays
  const pcm = new Int16Array(bytes.slice(0, bytes.length - (bytes.length % 2)).buffer), out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32768;
  return out;
}

// A masked recording, played to you alone: not through the agent channel, which the model listens to.
let ear = null, last = null;
export function playAlone(recording) {
  if (last) try { last.stop(); } catch { /* it had already ended */ }
  const data = pcmFloats(Uint8Array.from(atob(recording), (c) => c.charCodeAt(0)));
  ear ||= new AudioContext({ sampleRate: 16000 });
  const buffer = ear.createBuffer(1, data.length, 16000), source = ear.createBufferSource();
  buffer.copyToChannel(data, 0);
  source.buffer = buffer;
  source.connect(ear.destination);
  ear.resume();
  source.start();
  last = source;
}
