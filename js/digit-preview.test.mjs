import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { openDigitPreview } from './digit-preview.mjs';

const local = p => fileURLToPath(new URL(p,import.meta.url));
const model = local('../runs/full-v098/digit-experiment/filtered/cuewise-full.onnx');
const python = process.env.PYTHON || local('../.venv-train/bin/python');
const check = { skip: !existsSync(model) || !existsSync(python) };
const context = local('../runs/full-v098/digit-context/cuewise-full.onnx');

for (const [file,samples] of [[model,3840],[context,2560]]) {
  test(`a private turn clears queued audio for ${samples} sample blocks`,
    { skip: !existsSync(file) || !existsSync(python) }, async t => {
      const s = await openDigitPreview({model:file,python,threads:2});
      t.after(s.close);
      assert.equal(s.blockSamples,samples);
      const block = Buffer.alloc(samples*2,85);
      assert.equal((await s.push(block)).length,0);
      await s.setPrivate(true);
      assert.deepEqual(await s.push(block),Buffer.alloc(block.length));
      assert.deepEqual(await s.push(block),Buffer.alloc(block.length));
      await s.setPrivate(false);
      assert.deepEqual(await s.push(block),Buffer.alloc(block.length));
      const next = await s.push(block);
      assert.ok(next.equals(block) || next.equals(Buffer.alloc(block.length)));
      await assert.rejects(s.setPrivate('off'));
      await assert.rejects(s.push(block));
    });
}

test('no model means no fallback to raw audio', async () => {
  await assert.rejects(openDigitPreview());
  await assert.rejects(openDigitPreview({ model, threads: 0 }));
  await assert.rejects(openDigitPreview({ model, python:'/no-such-cuewise-python' }));
});

test('only filtered samples leave the local worker, including on disconnect',check,async t => {
  const s = await openDigitPreview({model,python});
  t.after(s.close);
  const pcm = Buffer.alloc(7680,44);
  assert.equal((await s.push(pcm,{forceMute:true})).length,0);
  assert.deepEqual(await s.push(pcm),Buffer.alloc(7680));
  assert.deepEqual(await s.finish(),Buffer.alloc(7680));
  await assert.rejects(s.push(pcm));
});

test('invalid samples terminate pending audio',check,async t => {
  const s = await openDigitPreview({model,python});
  t.after(s.close);
  await s.push(Buffer.alloc(100,53));
  await assert.rejects(s.push(Buffer.alloc(1)));
  await assert.rejects(s.finish());
});
