import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { openNoiseSuppression } from './noise-suppression.mjs';

const model = 'runs/full-v098/room-filter/cuewise-full.onnx';
const python = process.env.PYTHON || '.venv-train/bin/python';
test('one call per filter, fixed delay and exact tail', { skip: !existsSync(model) }, async t => {
  const open = async () => {
    const f = await openNoiseSuppression({ model, python });
    t.after(f.close);
    return f;
  };
  const f = await open();
  await assert.rejects(f.push(Buffer.alloc(512)), /512 mono/);
  const x = Buffer.alloc(1024);
  for (let i = 0; i < 512; i++) x.writeInt16LE(Math.round(4000 * Math.cos(i/9)), i * 2);
  const first = await f.push(x);
  assert.equal(first.length, x.length);
  assert.ok(!first.subarray(0,256).some(Boolean));
  assert.ok(first.subarray(256).some(Boolean));
  assert.equal((await f.finish()).length, 2*f.delaySamples);
  await assert.rejects(f.push(x), /closed/);
  const g = await open();
  assert.deepEqual(await g.push(Buffer.alloc(1024)), Buffer.alloc(1024));
});

test('rejects an incompatible model', async () => {
  await assert.rejects(openNoiseSuppression({ model: 'missing.onnx', python }));
});
