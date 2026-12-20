// The page's side of a Pipecat call: what it asks the server for, how each batch of packets gets its reads back, how
// the engine's own events reach "What happened", and how the agent's voice is scheduled, flagged and cut.
import { test } from 'node:test';
import assert from 'node:assert/strict';

const elements = new Map();
function element(id) {
  if (!elements.has(id)) {
    elements.set(id, { id, value: '', checked: false, disabled: false, hidden: false, textContent: '', innerHTML: '',
      children: [], scrollHeight: 0, scrollTop: 0, clientHeight: 0, setAttribute() {}, addEventListener() {},
      append() {}, remove() {}, querySelector: () => null,
      get lastChild() { return element(Symbol('child')); }, get firstChild() { return null; },
      classList: { contains: () => false, toggle() {}, add() {}, remove() {} } });
  }
  return elements.get(id);
}
globalThis.document = { getElementById: element, createElement: () => element(Symbol('new')) };

const sockets = [], posted = [];
globalThis.WebSocket = class {
  static OPEN = 1;
  constructor(url) {
    this.url = url;
    this.sent = [];
    this.readyState = 1;
    sockets.push(this);
    queueMicrotask(() => this.onopen());
  }
  send(data) { this.sent.push(data); }
  close() { this.readyState = 3; this.closed = true; this.onclose?.(); }
  event(fields) { this.onmessage({ data: JSON.stringify(fields) }); }
  audio(samples) { this.onmessage({ data: new Int16Array(samples).buffer }); }
};
globalThis.fetch = (url, init) => {
  posted.push({ url, body: JSON.parse(init.body) });
  return Promise.resolve(Response.json({ url: 'ws://127.0.0.1:9999' }));
};

const { S, fresh, on } = await import('../examples/mic_console/static/core.js');
const { connect, request, close } = await import('../examples/mic_console/static/pipecat.js');

const flags = [];
on('playing', (playing) => flags.push(playing));

function audio() {
  const sources = [];
  const ctx = {
    currentTime: 1,
    createBuffer: (channels, length, rate) => ({ duration: length / rate, copyToChannel() {} }),
    createBufferSource() {
      const source = { connect() {}, start(at) { this.at = at; }, stop() { this.stopped = true; } };
      sources.push(source);
      return source;
    },
  };
  return { a: { ctx, agentGain: {}, metrics: { model: [], decision: [], playback: [] } }, sources };
}

const agent = { provider: 'vertex', model: 'gemini-x', location: 'global', voice: 'voice1', prompt: 'Be brief.',
  tts_model: 'eleven_flash_v2_5', language: 'en', greet: false, greeting: 'Hello!', autoStop: true, pace: false };

async function call(settings = agent) {
  S.sid = 'abc';
  S.stats = fresh();
  S.entries.length = 0;
  S.clock = 0;
  flags.length = 0;
  const { a, sources } = audio();
  const made = await connect(a, settings);
  S.engine = made;
  return { made, a, sources, socket: sockets.at(-1) };
}

test('the page asks for an engine for its own call, with its interruption and pace switches', async () => {
  await call();
  assert.equal(posted.at(-1).url, '/api/agent/pipecat?sid=abc');
  assert.deepEqual(posted.at(-1).body, { provider: 'vertex', model: 'gemini-x', location: 'global', voice: 'voice1',
    prompt: 'Be brief.', tts_model: 'eleven_flash_v2_5', language: 'en', greeting: '', interruptions: true, pace: false });
  assert.equal(sockets.at(-1).url, 'ws://127.0.0.1:9999');
  await call({ ...agent, greet: true, autoStop: false, pace: true });
  assert.deepEqual([posted.at(-1).body.greeting, posted.at(-1).body.interruptions, posted.at(-1).body.pace], ['Hello!', false, true]);
});

test('each batch of records goes out whole and gets the reads the engine sends back, in order', async () => {
  const { made, socket } = await call();
  const first = new Uint8Array(2 * 2049), second = new Uint8Array(2049);
  const answers = [request(made, first), request(made, second)];
  assert.deepEqual(socket.sent, [first, second]);
  socket.event({ type: 'reads', frames: [[32, 0.1], [64, 0.2]], events: [{ type: 'speech_start', t: 64 }] });
  socket.event({ type: 'you', text: 'between the reads', seconds: 1, hear_ms: 40 });
  socket.event({ type: 'reads', frames: [[96, 0.3]], events: [] });
  const [one, two] = await Promise.all(answers);
  assert.deepEqual(one.frames, [[32, 0.1], [64, 0.2]]);
  assert.deepEqual(one.events, [{ type: 'speech_start', t: 64 }]);
  assert.deepEqual(two.frames, [[96, 0.3]]);
  assert.deepEqual(S.entries.map((e) => e.type), ['you']);
});

test("the engine's own events land in the record with the page's clock, and the answer time feeds the medians", async () => {
  const { a, socket } = await call();
  S.clock = 1200;
  for (const event of [{ type: 'engine', stt: 'scribe_v2_realtime', llm: 'gemini-x', tts: 'flash', detector: 'live stream (adaptive)', room_filter: true },
    { type: 'you', text: 'book a table', seconds: 1.5, hear_ms: 40, streaming: true },
    { type: 'agent', text: 'Sure.', waited_ms: 310, response_ms: 900 },
    { type: 'problem', title: 'Pipecat reported an error', text: 'quota' }]) socket.event(event);
  assert.deepEqual(S.entries.map((e) => e.type), ['info', 'you', 'agent', 'problem']);
  assert.ok(S.entries.every((e) => e.t === 1200));
  assert.match(S.entries[0].text, /^Cuewise takes the turns \(live stream \(adaptive\), room filter before speech-to-text\)/);
  assert.deepEqual(a.metrics.playback, [900]);
  assert.equal(S.stats.answer, 900);
  assert.equal(S.agentError, 'quota');
  S.agentError = null;
});

test("the agent's voice plays back to back, counts as playing until its last piece ends, and a stop cuts it all", async () => {
  const { socket, sources } = await call();
  socket.audio(new Array(1600).fill(1000));
  socket.audio(new Array(1600).fill(1000));
  assert.equal(sources.length, 2);
  assert.ok(Math.abs(sources[1].at - sources[0].at - 0.1) < 1e-9);
  assert.deepEqual(flags, [true]);
  sources[0].onended();
  assert.deepEqual(flags, [true]);
  sources[1].onended();
  assert.deepEqual(flags, [true, false]);
  socket.audio(new Array(1600).fill(1000));
  socket.audio(new Array(1600).fill(1000));
  socket.event({ type: 'stop_audio' });
  assert.ok(sources.slice(2).every((source) => source.stopped));
  assert.deepEqual(flags, [true, false, true, false]);
});

test('closing ends the call quietly and fails any batch still waiting for its reads', async () => {
  const { made, socket } = await call();
  const waiting = request(made, new Uint8Array(2049));
  close(made);
  assert.ok(socket.closed);
  await assert.rejects(waiting, /closed the connection/);
  await assert.rejects(request(made, new Uint8Array(2049)), /not connected/);
});
