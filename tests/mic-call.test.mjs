// A whole agent-mode call, scripted the way the real services behaved in recorded calls: ElevenLabs sends no answer
// for audio without words, sends finals late or never, and the reply model answers whenever it answers.
import { test } from 'node:test';
import assert from 'node:assert/strict';

const elements = new Map();
function element(id) {
  if (!elements.has(id)) {
    elements.set(id, { id, value: '', checked: false, disabled: false, hidden: false, textContent: '', innerHTML: '',
      children: [], scrollHeight: 0, scrollTop: 0, clientHeight: 0, setAttribute() {}, addEventListener() {},
      append() {}, querySelector: () => null, classList: { contains: () => false, toggle() {}, add() {}, remove() {} } });
  }
  return elements.get(id);
}
globalThis.document = { getElementById: element, createElement: () => element(Symbol('new')) };
element('llm_provider').value = 'gemini';
element('stream_stt').checked = true;
element('tts_model').value = 'eleven_v3';     // a voice that cannot stream, so a reply stops at its first request

const sockets = [], requests = [];
globalThis.WebSocket = class {
  constructor(url) { this.url = new URL(url); this.sent = []; sockets.push(this); }
  send(data) { this.sent.push(JSON.parse(data)); }
  close() { this.closed = true; }
  receive(message_type, fields = {}) { this.onmessage({ data: JSON.stringify({ message_type, ...fields }) }); }
};
globalThis.fetch = (url, init) => {
  const body = JSON.parse(init.body), name = new URL(url, 'http://page').pathname.split('/').pop();
  if (name === 'realtime') return Promise.resolve(Response.json({ token: 'one-use' }));
  if (name === 'warm' || name === 'undo') return Promise.resolve(Response.json({}));
  return new Promise((resolve, reject) => {
    const request = { name, body, resolve, aborted: false };
    requests.push(request);
    init.signal?.addEventListener('abort', () => {
      request.aborted = true;
      reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
    });
  });
};

const { S, emit } = await import('../examples/mic_console/static/core.js');
const { initTalk } = await import('../examples/mic_console/static/talk.js');
initTalk();

const settle = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r)); };
const voice = () => ({ mic: new Int16Array(512).fill(800), pass: true });
const thoughts = () => requests.filter((r) => r.name === 'think');
const fullHears = () => requests.filter((r) => r.name === 'hear');
const titles = () => S.entries.map((e) => e.title || e.type);

async function call(t) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  requests.length = sockets.length = 0;
  Object.assign(S, { running: true, sid: 'call', mode: 'agent', clock: 0, entries: [],
    keys: { elevenlabs: true, gemini: true, openai: false, vertex: false } });
  emit('started');
  await settle();
  const ears = sockets.find((s) => s.url.pathname.includes('speech-to-text'));
  ears.receive('session_started');
  t.after(() => emit('stopped'));
  let turn = 0;
  return {
    ears,
    async speak(text, packets = 6) {
      emit('event', { type: 'speech_start', t: S.clock });
      for (let i = 0; i < packets; i++) emit('packet', voice());
      if (text) ears.receive('partial_transcript', { text });
      await settle();
    },
    async reply() {
      emit('event', { type: 'reply', turn: ++turn, t: S.clock, decision_ms: 0, waited_ms: 224 });
      await settle();
    },
    async wait(ms) {
      t.mock.timers.tick(ms);
      await settle();
    },
    commits: () => ears.sent.filter((m) => m.commit).length,
  };
}

test('a noise is not sent anywhere and the agent stays quiet', async (t) => {
  const c = await call(t);
  await c.speak('');
  await c.reply();
  await c.wait(400);
  assert.equal(c.commits(), 0);
  assert.equal(thoughts().length, 0);
  assert.equal(fullHears().length, 0);
  assert.ok(titles().includes('No words in that turn'));
});

test('a spoken turn reaches the reply model as soon as its final transcript arrives', async (t) => {
  const c = await call(t);
  await c.speak('book a flight');
  await c.reply();
  assert.equal(thoughts().length, 0, 'waits for the final, not a timer');
  c.ears.receive('committed_transcript', { text: 'book a flight to Delhi' });
  await c.wait(0);
  assert.deepEqual(thoughts().map((r) => r.body.text), ['book a flight to Delhi']);
  assert.equal(fullHears().length, 0);
});

test('a final that never comes costs 800 ms at most, and the next turn gets its own text', async (t) => {
  const c = await call(t);
  await c.speak('what time is it');
  await c.reply();
  await c.wait(799);
  assert.equal(thoughts().length, 0);
  await c.wait(1);
  assert.deepEqual(thoughts().map((r) => r.body.text), ['what time is it']);
  assert.equal(fullHears().length, 0);
  assert.ok(titles().includes('Turn went with its live text'));
  thoughts()[0].resolve(Response.json({ error: 'stop here' }, { status: 500 }));
  await c.wait(0);
  await c.speak('and the date');
  await c.reply();
  c.ears.receive('committed_transcript', { text: 'and the date' });
  await c.wait(0);
  assert.deepEqual(thoughts().map((r) => r.body.text), ['what time is it', 'and the date']);
});

test('a late final arriving while the caller already speaks again keeps their new words', async (t) => {
  const c = await call(t);
  await c.speak('book a flight');
  await c.reply();
  await c.wait(800);
  thoughts()[0].resolve(Response.json({ error: 'stop here' }, { status: 500 }));
  await c.wait(0);
  await c.speak('to Mumbai');
  c.ears.receive('committed_transcript', { text: 'book a flight' });       // the first turn's final, late
  await c.reply();
  c.ears.receive('committed_transcript', { text: 'to Mumbai please' });
  await c.wait(0);
  assert.deepEqual(thoughts().map((r) => r.body.text), ['book a flight', 'to Mumbai please']);
});

test('a sound while a reply is on its way keeps the reply; words drop it and both turns are answered together', async (t) => {
  const c = await call(t);
  await c.speak('book a flight');
  await c.reply();
  c.ears.receive('committed_transcript', { text: 'book a flight' });
  await c.wait(0);
  const first = thoughts()[0];
  await c.speak('');
  await c.reply();
  await c.wait(400);
  assert.equal(first.aborted, false);
  assert.ok(titles().includes('Ignored a sound without words'));
  await c.speak('to Delhi');
  assert.equal(first.aborted, true);
  await c.reply();
  c.ears.receive('committed_transcript', { text: 'to Delhi' });
  await c.wait(0);
  assert.equal(thoughts().at(-1).body.text, 'book a flight to Delhi');
});
