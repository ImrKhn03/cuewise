import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { loadCuewise } from './cuewise.mjs';

const python = process.env.PYTHON || '.venv-train/bin/python';
const model = 'runs/release-v0.8/cuewise-v0.8.int8.onnx';
const pauseModel = process.env.PAUSE_MODEL || 'runs/endpoint-v08/cuewise-pause.int8.onnx';

test('invalid executable fails startup', async () => {
  await assert.rejects(loadCuewise({ model, python: './no-such-python' }), /ENOENT/);
});

test('local graphs and independent timer options', {
  skip: !(existsSync(model) && existsSync(pauseModel)),
}, async () => {
  const cw = await loadCuewise({ python, model, pauseModel, policy: { reply_timeout_ms: 0 },
    pausePolicy: { end_of_turn_threshold: 1, silence_slope: 0, reply_timeout_ms: 725 } });
  const pcm = Buffer.alloc(32000);
  try {
    await assert.rejects(cw.predict(Buffer.alloc(1)), /PCM16/);
    await assert.rejects(cw.predict(pcm, { silenceMs: NaN }), /silenceMs/);
    const [a, b, c, d] = await Promise.all([
      cw.predict(pcm, { quickPause: true, silenceMs: 724 }),
      cw.predict(pcm, { quickPause: true, silenceMs: 725 }),
      cw.predict(pcm, { quickPause: true, agentSpeaking: true, agentAudio: pcm }),
      cw.predict(pcm, { silenceMs: 200 }),
    ]);
    assert.equal(a.cue.model, cw.info.pause_model);
    assert.equal(a.cue.reply_after_ms, 725);
    assert.notEqual(a.action, 'end_turn');
    assert.equal(b.action, 'end_turn');
    assert.equal(c.cue.model, cw.info.model);
    assert.ok(['interrupt', 'ignore'].includes(c.action));
    assert.equal(typeof d.cue.speaking_rate, 'number');
    assert.equal(typeof d.cue.language, 'string');
    assert.equal(typeof d.cue.echo, 'number');
  } finally {
    await cw.close();
  }
  await assert.rejects(cw.predict(pcm), /closed/);
});

const fullPreview = 'runs/full-v098/room-filter/cuewise-full.onnx';
test('a continuation score cannot block the default Full worker reply even with zero silence',
  { skip: !existsSync(fullPreview) }, async () => {
    // Force both thresholds to pass, independent of the sound in this fixture.
    const policy = { hold_threshold: 0, end_of_turn_threshold: 0 };
    const pcm = Buffer.alloc(32000);
    for (const hold of [undefined, 0, 1500]) {
      const cw = await loadCuewise({ model: fullPreview, python, policy: { ...policy, max_hold_ms: hold } });
      try {
        for (const silenceMs of [0, 224, 512]) {
          const { action, cue } = await cw.predict(pcm, { silenceMs });
          assert.ok(Number.isFinite(cue.will_continue));
          assert.equal(action, hold ? 'hold' : 'end_turn');
          assert.equal(cue.reply_after_ms, hold || 0);
        }
      } finally {
        await cw.close();
      }
    }
  });
