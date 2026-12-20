import test from 'node:test';
import assert from 'node:assert/strict';
import { S } from '../examples/mic_console/static/core.js';
import { availableWriter, keyHint, ready, consoleModels, payload } from '../examples/mic_console/static/settings.js';

test('a call sends only the reply settings you changed, and never a continuation hold', t => {
  const values = { p_reply_timeout_ms: '800', pause_reads: '200,500,800,1200', overlap_reads: '500,800', threads: '4' };
  globalThis.document = { getElementById: id => ({ value: values[id] ?? '', checked: false }) };
  t.after(() => { delete globalThis.document; });
  assert.deepEqual(payload().policy, { reply_timeout_ms: 800 });
  assert.deepEqual(payload(true).policy, {});
  assert.deepEqual(payload().host.pause_reads, [200, 500, 800, 1200]);
});

test('the lab opens on the measured preview and keeps explicit comparisons exact', () => {
  const stable = { id: 'runs/full-v097/candidate/cuewise-full.onnx', label: 'Full v0.9.7 (candidate)' };
  const room = { id: 'runs/full-v098/room-filter/cuewise-full.onnx', label: 'Full v0.9.8 (room filter preview)' };
  const models = [stable, room];
  assert.deepEqual(consoleModels(models, null), { first: room.id, listed: [room, stable] });
  assert.equal(consoleModels([stable], null).first, stable.id);
  assert.equal(consoleModels(models, 'room-filter').first, room.id);
  assert.throws(() => consoleModels(models, 'missing'), /unavailable/);
  assert.equal(models[0], stable);
});

test('a single configured provider replaces a missing default only while idle', () => {
  const keys = { elevenlabs: true, vertex: true, gemini: false };
  assert.equal(availableWriter(keys, 'gemini', false), 'vertex');
  assert.equal(availableWriter(keys, 'gemini', true), 'gemini');
  assert.equal(availableWriter({ ...keys, openai: true }, 'gemini', false), 'gemini');
  assert.equal(availableWriter({ ...keys, openai: true }, 'openai', false), 'openai');
  assert.equal(availableWriter({ openai: true }, 'gemini', false), 'openai');
  assert.equal(availableWriter({}, 'vertex', false), 'vertex');
});

test('agent readiness and instructions use the same provider', t => {
  const select = { value: 'gemini' }, saved = S.keys;
  globalThis.document = { getElementById: () => select };
  t.after(() => { delete globalThis.document; S.keys = saved; });
  S.keys = { elevenlabs: true, vertex: true };
  assert.equal(ready(), false);
  assert.match(keyHint(), /Choose Gemini on Vertex AI/);
  select.value = 'vertex';
  assert.equal(ready(), true);
  S.keys.elevenlabs = false;
  assert.equal(ready(), false);
  assert.match(keyHint(), /ElevenLabs/);
});
