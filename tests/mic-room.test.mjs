import { test } from 'node:test';
import assert from 'node:assert/strict';
import { RoomGuard } from '../examples/mic_console/static/realtime.js';
import { S, emit } from '../examples/mic_console/static/core.js';
import { initTalk } from '../examples/mic_console/static/talk.js';

function frame(g, level, playing = false) {
  const packet = { mic: new Int16Array(512).fill(level), playing };
  g.filter(packet);
  g.observe(packet.near);
  assert.equal(packet.mic[0], level, 'Cuewise always hears the microphone unchanged');
  return packet.pass;
}

test('one click and faint background speech do not open the floor', () => {
  const g = new RoomGuard();
  const click = { mic: new Int16Array(512), playing: false };
  click.mic[5] = 32000;
  g.filter(click);
  assert.equal(click.pass, false);
  assert.equal(click.mic[5], 32000);
  for (let i = 0; i < 60; i++) assert.equal(frame(g, 40, true), true);
  assert.equal(g.overlap, false);
  assert.equal(g.speech, false);
  for (let i = 0; i < 3; i++) frame(g, 1000, true);
  assert.equal(g.overlap, false);
  frame(g, 1000, true);
  assert.equal(g.overlap, true);
  for (let i = 0; i < 27; i++) frame(g, 0, true);
  assert.equal(g.overlap, false);
  assert.equal(g.speech, true);
  g.resetTurn();
  assert.equal(g.speech, false);
});

test('a quiet caller survives, distant sounds after loud speech stay out', () => {
  const g = new RoomGuard();
  for (let i = 0; i < 6; i++) assert.equal(frame(g, 170), true);
  assert.ok(g.speech);
  for (let i = 0; i < 20; i++) frame(g, 5000);
  for (let i = 0; i < 8; i++) frame(g, 0);
  g.resetTurn();
  for (let i = 0; i < 8; i++) assert.equal(frame(g, 170, false), false);
  assert.equal(g.speech, false);
  assert.equal(frame(new RoomGuard(), 170), true);
});

test('a batch transcription in flight survives a sound, then yields to a real correction', async t => {
  const before = globalThis.fetch;
  t.after(() => { globalThis.fetch = before; delete globalThis.document; });
  const el = { value: '', checked: false, setAttribute() {}, addEventListener() {},
    classList: { contains: () => false }, children: [], append() {} };
  globalThis.document = { getElementById: id => id === 'llm_provider' ? { value: 'gemini' } : el,
    createElement: () => ({}) };
  const requests = [];
  globalThis.fetch = async (url, opts) => {
    const body = JSON.parse(opts.body);
    return new Promise(resolve => requests.push({ url, body, signal: opts.signal, resolve }));
  };
  initTalk();
  Object.assign(S, { running: true, sid: 'test', mode: 'agent', keys: { elevenlabs: true, gemini: true } });
  const tick = () => new Promise(r => setImmediate(r));
  const reply = turn => emit('event', { type: 'reply', turn, foreground: true });
  reply(1);
  await tick();
  assert.equal(requests.length, 1);
  emit('event', { type: 'speech_start' });
  assert.equal(requests[0].signal.aborted, false);
  reply(2);
  await tick();
  requests[1].resolve(Response.json({ text: '' }));
  await tick();
  assert.equal(requests[0].signal.aborted, false);
  assert.equal(S.entries.some(e => e.type === 'cancelled'), false);
  emit('event', { type: 'speech_start' });
  reply(3);
  await tick();
  requests[2].resolve(Response.json({ text: 'please wait' }));
  await tick();
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(S.entries.filter(e => e.type === 'cancelled').length, 1);
  assert.equal(requests[3].body.first, 1);
  assert.equal(requests[3].body.last, 3);
  emit('stopped');
});
