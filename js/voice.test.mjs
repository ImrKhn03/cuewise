import assert from 'node:assert/strict';
import { test } from 'node:test';
import { existsSync } from 'node:fs';
import { DraftTracker, ReviewedRecording, loadFull, suggestedSettings } from './voice.mjs';

test('transcript revisions and resumed speech cancel speculative drafts', () => {
  const draft = new DraftTracker();
  const cue = { action: 'wait', sentence_complete: .95, will_continue: .1 };
  assert.equal(draft.update('Book a car', cue), 'wait');
  assert.equal(draft.update('Book a car', cue), 'start');
  assert.equal(draft.update('Book a car', cue), 'keep');
  assert.equal(draft.update('Book a car now', cue), 'cancel');
  assert.equal(draft.update('Book a car now', cue), 'start');
  assert.equal(draft.reset(), 'cancel');
  assert.equal(draft.update('Book a car now', { action: 'end_turn' }, true), 'wait');
  assert.equal(draft.update('Hello', cue, true), 'start');
  assert.equal(draft.update('Hello', { action: 'end_turn' }, true), 'use');
  assert.equal(draft.update('Hello', { action: 'end_turn' }, true), 'wait');
});

test('settings use timestamps and the expected response', () => {
  const words = Array.from({ length: 6 }, (_, i) => ({ text: 'x', start: i / 6, end: (i + 1) / 6 }));
  assert.deepEqual(suggestedSettings(words, 'digits'), {
    tts_speed: 1.15, stt_end_of_turn_ms: 700, keyword_hints: ['zero', 'oh', 'double'],
  });
  assert.throws(() => suggestedSettings(words.reverse()), /timing/);
});

test('reviewed audio carries masks across packets and mutes private spans over tones', () => {
  const rec = new ReviewedRecording();
  const pcm = Buffer.alloc(16000, 1);
  rec.push(pcm);
  const first = rec.release(.5, [
    { text: 'Test!', start: .1, end: .9 }, { text: '123', start: .3, end: .6 },
    { text: 'Alice', start: .7, end: .8 },
  ], { sensitive: [2], bleep: ['test'], paddingMs: 0 });
  rec.push(pcm);
  assert.throws(() => rec.release(1, [{ text: '8', start: .1, end: .2 }]), /Late/);
  const output = Buffer.concat([first, rec.release(1, [])]);
  assert.equal(output.readInt16LE(0), 257);
  assert.equal(output.readInt16LE(2 * 1604), 4000);
  assert.ok(output.subarray(9600, 19200).every(v => v === 0));
  assert.ok(output.subarray(22400, 25600).every(v => v === 0));
  assert.equal(output.readInt16LE(31998), 257);
  assert.ok(pcm.every(v => v === 1));
  rec.close();
  assert.throws(() => rec.release(1, []), /closed/);
});

const model = 'runs/full-v094/timed/cuewise-full.onnx';
test('one graph, all outputs, independent callers, no stale decisions', { skip: !existsSync(model) }, async () => {
  const voice = await loadFull({ policy: { reply_timeout_ms: 1500 }, python: process.env.PYTHON || '.venv-train/bin/python' });
  const a = voice.call(), b = voice.call();
  try {
    assert.equal(voice.info.languages.length, 23);
    assert.equal(voice.info.barge_in_threshold, .5);
    assert.equal(voice.info.pause_model, undefined);
    const pcm = Buffer.alloc(32000);
    assert.equal((await a.predict(pcm)).noAudio, true);
    await assert.rejects(a.predict(pcm, { silenceMs: -1 }), /silenceMs/);
    for (let i = 0; i < 16000; i++) pcm.writeInt16LE(Math.round(Math.sin(i / 8) * 4000), 2 * i);
    const stale = a.predict(pcm);
    a.resume();
    assert.equal(await stale, null);
    const [pause, talk] = await Promise.all([a.predict(pcm, { silenceMs: 1500 }),
      b.predict(pcm, { agentAudio: pcm, agentSpeaking: true })]);
    assert.equal(pause.action, 'end_turn');
    assert.equal(pause.cue.echo, undefined);
    const raw = await a.predict(pcm, { silenceMs: 1500, rawEchoWhenSilent: true });
    assert.ok(Number.isFinite(raw.cue.echo));
    assert.equal(raw.action, pause.action);
    for (const field of ['end_of_turn', 'will_continue', 'phone_line', 'speaking_rate', 'language',
                         'noise', 'sentence_complete', 'barge_in', 'backchannel', 'voice_activity']) {
      assert.equal(raw.cue[field], pause.cue[field], field);
    }
    await assert.rejects(a.predict(pcm, { rawEchoWhenSilent: 1 }), /rawEchoWhenSilent/);
    assert.equal(talk.cue.model, pause.cue.model);
    for (const name of ['barge_in', 'echo', 'backchannel', 'end_of_turn', 'will_continue',
      'noise', 'phone_line', 'sentence_complete', 'speaking_rate', 'language_probability']) {
      assert.ok(Number.isFinite(talk.cue[name]), name);
    }
    assert.equal(typeof talk.cue.language, 'string');
    assert.equal(talk.cue.echo, 1);
    assert.equal(talk.action, 'ignore');
    a.close();
    await assert.rejects(a.predict(pcm), /closed/);
  } finally {
    a.close(); b.close(); await voice.close();
  }
});

test('superseded windows do not fill the worker queue', { skip: !existsSync(model) }, async () => {
  const voice = await loadFull({ model, maxPending: 2, threads: 1, python: process.env.PYTHON || '.venv-train/bin/python' });
  const a = voice.call(), b = voice.call();
  const pcm = Buffer.alloc(32000, 1);
  try {
    const first = a.predict(pcm, { silenceMs: 1500 });
    const stale = Array.from({ length: 12 }, () => b.predict(pcm, { silenceMs: 200 }));
    b.resume();
    const last = b.predict(pcm, { silenceMs: 1500 });
    pcm.fill(0);
    assert.deepEqual(await Promise.all(stale), Array(12).fill(null));
    assert.equal((await first).action, 'end_turn');
    assert.equal((await last).action, 'end_turn');
  } finally {
    a.close(); b.close(); await voice.close();
  }
});

test('parallel callers retain their own replies and explicit settings', { skip: !existsSync(model) }, async () => {
  const voice = await loadFull({ model, parallel: 2, threads: 1, policy: { barge_in_threshold: .7 },
    python: process.env.PYTHON || '.venv-train/bin/python' });
  const calls = Array.from({length: 6}, () => voice.call());
  const pcm = Buffer.alloc(32000, 2);
  try {
    assert.equal(voice.info.parallel, 2);
    assert.equal(voice.info.barge_in_threshold, .7);
    const answers = await Promise.all(calls.map((call, i) => call.predict(pcm, i % 2 ?
      { silenceMs: 1500 } : { agentSpeaking: true, agentAudio: pcm })));
    answers.forEach((r, i) => {
      if (i % 2) assert.equal(r.action, 'end_turn');
      else assert.ok(['ignore', 'interrupt'].includes(r.action));
    });
  } finally {
    for (const c of calls) c.close();
    await voice.close();
  }
});

test('streaming VAD tracks packet time per call and rejects misaligned playback', { skip: !existsSync(model) }, async () => {
  const voice = await loadFull({ python: process.env.PYTHON || '.venv-train/bin/python' });
  const a = voice.call(), b = voice.call();
  try {
    assert.ok(voice.info.skills.includes('voice_activity'));
    const silence = Buffer.alloc(1024);
    const first = a.vad(silence);
    await assert.rejects(a.vad(silence), /Await/);
    assert.deepEqual(await first, { probability: 0, microphone_probability: 0, playback_match: false,
                                    event: null, speaking: false, at_ms: 32, silence_ms: 32 });
    await assert.rejects(b.vad(Buffer.alloc(3)), /PCM16/);
    await assert.rejects(b.vad(silence, Buffer.alloc(128)), /matching/);
    const tone = Buffer.alloc(1024);
    for (let i = 0; i < 512; i++) tone.writeInt16LE(Math.trunc(8000 * Math.sin(i / 6)), i * 2);
    assert.equal((await a.vad(tone, tone)).at_ms, 64);
    assert.equal((await b.vad(silence)).at_ms, 32);
    const full = await b.predict(tone);
    assert.ok(Number.isFinite(full.cue.voice_activity));
    a.close();
    await assert.rejects(a.vad(silence), /closed/);
  } finally {
    a.close(); b.close(); await voice.close();
  }
});

test('only an explicit 500 ms caller onset can change the interruption readout', { skip: !existsSync(model) }, async () => {
  const voice = await loadFull({ model, python: process.env.PYTHON || '.venv-train/bin/python' });
  const call = voice.call();
  try {
    const pcm = Buffer.alloc(256000), agentAudio = Buffer.alloc(256000);
    for (let i = 0; i < pcm.length / 2; i++) {
      pcm.writeInt16LE(Math.round(5000 * Math.sin(i / 10) * Math.cos(i / 701)), i * 2);
      agentAudio.writeInt16LE(Math.round(4000 * Math.sin(i / 7) * Math.sin(i / 307)), i * 2);
    }
    const opts = { agentSpeaking: true, agentAudio };
    const early = await call.predict(pcm, { ...opts, overlapMs: 300 });
    const base = await call.predict(pcm, opts);
    const timed = await call.predict(pcm, { ...opts, overlapMs: 500 });
    assert.equal(base.cue.barge_in, early.cue.barge_in);
    assert.notEqual(base.cue.barge_in, timed.cue.barge_in);
    for (const name of ['end_of_turn', 'will_continue', 'language', 'language_probability',
      'sentence_complete', 'noise', 'phone_line', 'speaking_rate', 'voice_activity', 'echo']) {
      assert.equal(base.cue[name], timed.cue[name], name);
    }
    await assert.rejects(call.predict(pcm, { ...opts, overlapMs: -1 }), /overlapMs/);
    const silent = await call.predict(pcm, { agentSpeaking: true, overlapMs: 500 });
    assert.equal(silent.cue.barge_in, (await call.predict(pcm, { agentSpeaking: true })).cue.barge_in);
  } finally {
    call.close();
    await voice.close();
  }
});
