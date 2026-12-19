import test from 'node:test';
import assert from 'node:assert/strict';
import { Ears, Tokens, floorWords, callerWords } from '../examples/mic_console/static/realtime.js';
import { Voice, LIVE_VOICE, readReply } from '../examples/mic_console/static/voice.js';

const mic = new Int16Array(512).fill(10);
const tick = () => new Promise((resolve) => setImmediate(resolve));

function fakeNetwork(t) {
  const sockets = [], asked = [];
  const old = { fetch: globalThis.fetch, WebSocket: globalThis.WebSocket };
  t.after(() => Object.assign(globalThis, old));
  globalThis.fetch = async (_url, init) => {
    asked.push(JSON.parse(init.body).kind);
    return Response.json({ token: 'one-use-' + asked.length });
  };
  globalThis.WebSocket = class {
    static OPEN = 1;
    constructor(url) { this.url = new URL(url); this.sent = []; this.readyState = 0; sockets.push(this); }
    send(data) { this.sent.push(JSON.parse(data)); }
    close() { this.closed = true; this.readyState = 3; }
    receive(message_type, fields = {}) { this.onmessage({ data: JSON.stringify({ message_type, ...fields }) }); }
  };
  return { sockets, asked };
}

async function listening(t, settings = {}) {
  const net = fakeNetwork(t);
  const ears = new Ears(new Tokens('test', 'stt'), settings);
  t.after(() => ears.close());
  await tick();
  const socket = net.sockets[0];
  socket.receive('session_started');
  return { ...net, ears, socket };
}

const commits = (socket) => socket.sent.filter((m) => m.commit).length;

test('a spoken turn gets its final text and the connection stays open', async (t) => {
  const { ears, socket, sockets } = await listening(t, { language: 'hi' });
  assert.equal(socket.url.searchParams.get('commit_strategy'), 'manual');
  assert.equal(socket.url.searchParams.get('language_code'), 'hi');
  for (let i = 0; i < 6; i++) ears.push(mic);
  assert.deepEqual(socket.sent.map((m) => m.commit), [false]);     // whole 128 ms chunks, one packet held back
  socket.receive('partial_transcript', { text: 'book a flight' });
  const turn = ears.take();
  assert.equal(commits(socket), 1);
  socket.receive('committed_transcript', { text: 'book a flight to Delhi' });
  const got = await turn;
  assert.equal(got.text, 'book a flight to Delhi');
  assert.equal(got.final, true);
  assert.equal(got.samples, 6 * 512);
  assert.equal(sockets.length, 1);
});

test('a sound with no words is not committed: it is a noise and its audio stays with the next turn', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { ears, socket, sockets } = await listening(t);
  for (let i = 0; i < 3; i++) ears.push(mic);
  const noise = ears.take();
  t.mock.timers.tick(400);
  const got = await noise;
  assert.equal(got.text, '');
  assert.equal(got.noise, true);
  assert.equal(commits(socket), 0);
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'hello' });
  const turn = ears.take();
  socket.receive('committed_transcript', { text: 'hello' });
  const heard = await turn;
  assert.equal(heard.text, 'hello');
  assert.equal(heard.samples, 4 * 512);
  assert.equal(sockets.length, 1);
});

test('words that arrive while a quiet turn waits commit it after all', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { ears, socket } = await listening(t);
  ears.push(mic);
  const turn = ears.take();
  t.mock.timers.tick(200);
  socket.receive('partial_transcript', { text: 'yes' });
  assert.equal(commits(socket), 1);
  socket.receive('committed_transcript', { text: 'yes' });
  assert.equal((await turn).text, 'yes');
});

test('a final later than 800 ms: the turn goes with its live text, and the late final is not repeated', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { ears, socket } = await listening(t);
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'book a flight' });
  const first = ears.take();
  t.mock.timers.tick(800);
  const got = await first;
  assert.equal(got.text, 'book a flight');
  assert.equal(got.final, false);
  socket.receive('committed_transcript', { text: 'book a flight' });
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'to Delhi' });
  const second = ears.take();
  socket.receive('committed_transcript', { text: 'to Delhi' });
  assert.equal((await second).text, 'to Delhi');
});

test('a commit the service never answers does not swallow the next turn', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { ears, socket, sockets } = await listening(t);
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'hello there' });
  const first = ears.take();
  t.mock.timers.tick(800);
  assert.equal((await first).text, 'hello there');
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'what time is it' });
  const second = ears.take();
  socket.receive('committed_transcript', { text: 'what time is it' });
  const got = await second;
  assert.equal(got.text, 'what time is it');
  assert.equal(got.final, true);
  assert.equal(sockets.length, 1);
});

test('text the service finalised on its own joins the next turn', async (t) => {
  const { ears, socket } = await listening(t);
  socket.receive('committed_transcript', { text: 'I wanted' });
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'to ask' });
  const turn = ears.take();
  socket.receive('committed_transcript', { text: 'to ask something' });
  assert.equal((await turn).text, 'I wanted to ask something');
});

test('with word times asked for, the timed copy is used and times count from the start of the turn', async (t) => {
  const { ears, socket } = await listening(t, { timed: true });
  for (let i = 0; i < 5; i++) ears.push(mic);
  socket.receive('partial_transcript', { text: 'hi' });
  const first = ears.take();
  socket.receive('committed_transcript', { text: 'hi' });
  socket.receive('committed_transcript_with_timestamps', { text: 'hi', words: [{ text: 'hi', start: 0.1, end: 0.2 }] });
  assert.equal((await first).words[0].start, 0.1);
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'there' });
  const second = ears.take();
  socket.receive('committed_transcript', { text: 'there' });
  assert.equal(ears.waiter !== null, true, 'waits for the timed copy');
  socket.receive('committed_transcript_with_timestamps', { text: 'there', words: [{ text: 'there', start: 0.18, end: 0.19 }] });
  const got = await second;
  assert.ok(Math.abs(got.words[0].start - (0.18 - 5 * 512 / 16000)) < 1e-9);
  assert.equal(got.samples, 512);
});

test('entities are waited for briefly, kept when they fit the text, and absent ones mean none were found', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { ears, socket } = await listening(t, { timed: true, detect: 'pii' });
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'I am' });
  const first = ears.take();
  socket.receive('committed_transcript_with_timestamps', { text: 'I am Ravi', words: [{ text: 'I', start: 0, end: 0.1 }] });
  socket.receive('committed_transcript_entities', { entities: [{ text: 'Ravi', entity_type: 'name', start_char: 5, end_char: 9 }] });
  assert.deepEqual((await first).entities.map((e) => e.text), ['Ravi']);
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'thanks' });
  const second = ears.take();
  socket.receive('committed_transcript_with_timestamps', { text: 'thanks', words: [{ text: 'thanks', start: 0, end: 0.3 }] });
  socket.receive('committed_transcript_entities', { entities: [{ text: 'Ravi', entity_type: 'name', start_char: 5, end_char: 9 }] });
  t.mock.timers.tick(300);
  const got = await second;
  assert.equal(got.text, 'thanks');
  assert.deepEqual(got.entities, [], 'a set that does not fit this text is not pinned on it');
});

test("the agent's turn is cut out: the final of its echo is dropped", async (t) => {
  const { ears, socket } = await listening(t);
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'how can I help you' });
  ears.cut();
  assert.equal(commits(socket), 1);
  socket.receive('committed_transcript', { text: 'how can I help you today' });
  ears.push(mic);
  socket.receive('partial_transcript', { text: 'my order' });
  const turn = ears.take();
  socket.receive('committed_transcript', { text: 'my order is late' });
  assert.equal((await turn).text, 'my order is late');
});

test('a cut with no words heard sends nothing to the service', async (t) => {
  const { ears, socket } = await listening(t);
  ears.push(mic);
  ears.cut();
  assert.equal(commits(socket), 0);
});

test('a turn committed before the connection is up, with nothing heard live, goes to a full request', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  fakeNetwork(t);
  const ears = new Ears(new Tokens('test', 'stt'));
  t.after(() => ears.close());
  ears.push(mic);
  const turn = ears.take();
  t.mock.timers.tick(1200);
  assert.equal(await turn, null);
});

test('a connection lost mid-turn gives that turn to a full request and opens a new one', async (t) => {
  const { ears, sockets } = await listening(t);
  ears.push(mic);
  sockets[0].receive('partial_transcript', { text: 'hello' });
  const turn = ears.take();
  sockets[0].onclose({ code: 1006, reason: '' });
  assert.equal(await turn, null);
  await tick();
  assert.equal(sockets.length, 2);
  assert.match(ears.reason, /closed \(1006\)/);
});

test('a refused connection is retried, then given up for the call', async (t) => {
  const { ears, sockets } = await listening(t);
  for (let i = 0; i < 3; i++) {
    sockets.at(-1).onclose({ code: 1008, reason: 'invalid token' });
    await tick();
  }
  assert.match(ears.dead, /invalid token/);
  assert.equal(await ears.take(), null);
});

test('Hindi words keep their vowel signs in the words rule', () => {
  const hindi = 'नमस्ते आपकी क्या मदद कर सकता हूँ';
  assert.equal(floorWords('आपकी क्या मदद', hindi), null);
  assert.equal(floorWords('रुको मेरी बात सुनो', hindi), 'रुको मेरी बात सुनो');
  assert.equal(callerWords('मदद रुको', hindi), 'रुको');
});

test('tokens are asked for ahead of use', async (t) => {
  const { asked } = fakeNetwork(t);
  const tokens = new Tokens('test', 'tts');
  assert.equal(await tokens.take(), 'one-use-1');
  assert.deepEqual(asked, ['tts', 'tts']);
  assert.equal(await tokens.take(), 'one-use-2');
});

test('the words rule ignores the agent\'s own words and acknowledgements', () => {
  const agent = 'I can help you with a lot of things, like answering questions';
  assert.equal(floorWords('I can help you', agent), null);                       // echo of the agent
  assert.equal(floorWords('okay', agent), null);
  assert.equal(floorWords('got it', agent), null);
  assert.equal(floorWords('wait stop', agent), 'wait stop');
  assert.equal(floorWords('can you book my flight', agent), 'can you book my flight');
  assert.equal(floorWords('a lot of things help flight Delhi', agent), 'flight delhi');

  const hindi = 'नमस्ते आपकी क्या मदद कर सकता हूँ';
  assert.equal(floorWords('आपकी क्या मदद', hindi), null);                         // its own words, letters intact
  assert.equal(floorWords('रुको मेरी बात सुनो', hindi), 'रुको मेरी बात सुनो');
  assert.equal(callerWords('मदद रुको', hindi), 'रुको');
});

test('the voice sends whole phrases as they are written and plays audio as it comes', async (t) => {
  const { sockets } = fakeNetwork(t);
  const voice = new Voice(new Tokens('test', 'tts'), { tts_model: 'eleven_flash_v2_5', voice: 'v1' });
  for (const piece of ['Sure', ', I can', ' help with that', ', it', ' is easy. Where', ' to?']) voice.say(piece);
  await tick();
  const socket = sockets[0];
  assert.equal(socket.url.pathname, '/v1/text-to-speech/v1/stream-input');
  assert.equal(socket.url.searchParams.get('auto_mode'), 'true');
  assert.equal(socket.url.searchParams.get('single_use_token'), 'one-use-1');
  socket.readyState = 1;
  socket.onopen();
  await voice.opened;
  assert.deepEqual(socket.sent.map((m) => m.text), [' ', 'Sure, I can help with that, ', 'it is easy. ']);
  voice.end();
  assert.deepEqual(socket.sent.slice(3).map((m) => m.text), ['Where to? ', '']);
  const reader = voice.body.getReader();
  socket.onmessage({ data: JSON.stringify({ audio: btoa('\x01\x00\x02\x00') }) });
  socket.onmessage({ data: JSON.stringify({ isFinal: true }) });
  assert.deepEqual([...(await reader.read()).value], [1, 0, 2, 0]);
  assert.equal((await reader.read()).done, true);
  assert.equal(voice.text, 'Sure, I can help with that, it is easy. Where to?');
});

test('a voice connection that ends before any audio fails its stream, so a full request can take over', async (t) => {
  const { sockets } = fakeNetwork(t);
  const voice = new Voice(new Tokens('test', 'tts'), {});
  await tick();
  sockets[0].onclose({ code: 1008, reason: 'model not served' });
  await assert.rejects(voice.opened, /model not served/);
  assert.equal(LIVE_VOICE('eleven_v4'), false);
  assert.equal(LIVE_VOICE('eleven_flash_v2_5'), true);
});

test('the streamed reply arrives piece by piece', async () => {
  const rows = [{ delta: 'Hello' }, { delta: ' there.' }, { text: 'Hello there.', ms: 420 }];
  const response = new Response(rows.map((r) => JSON.stringify(r) + '\n').join(''), { headers: { 'content-type': 'application/x-ndjson' } });
  const pieces = [];
  const full = await readReply(response, (d) => pieces.push(d));
  assert.deepEqual(pieces, ['Hello', ' there.']);
  assert.equal(full.ms, 420);
});
