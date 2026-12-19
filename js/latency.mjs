// Interleave local models on the same rolling 8 s PCM16 windows from stdin.
// Emits timing only. Run from the repository root with a local Python environment.
import { loadCuewise } from './cuewise.mjs';
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';
import { cpus } from 'node:os';

const paths = process.argv.slice(2);
if (!paths.length) throw new Error('Provide local ONNX model paths');
const clients = [];
const measurements = paths.map(() => []);
const python = process.env.PYTHON || '.venv-train/bin/python';
let count = 0;
try {
  for (const model of paths) clients.push(await loadCuewise({ python, model }));
  for await (const line of createInterface({ input: process.stdin })) {
    const pcm = Buffer.from(line, 'base64');
    for (let j = 0; j < clients.length; j++) {
      const index = (count + j) % clients.length;
      const start = performance.now();
      const result = await clients[index].predict(pcm, { silenceMs: 200 });
      const elapsed = performance.now() - start;
      if (count >= 3) measurements[index].push([elapsed, result.inference_ms]);
    }
    count++;
  }
  if (count <= 3) throw new Error('Need more than three PCM16 windows');
  const quantile = (xs, p) => xs.sort((a, b) => a - b)[Math.ceil(p * xs.length) - 1];
  const results = paths.map((model, i) => {
    const wall = measurements[i].map(([ms]) => ms);
    const internal = measurements[i].map(([, ms]) => ms);
    return { model, wall_p50_ms: quantile(wall, .5), wall_p95_ms: quantile(wall, .95),
             worker_p50_ms: quantile(internal, .5), worker_p95_ms: quantile(internal, .95) };
  });
  console.log(JSON.stringify({ cpu: cpus()[0].model, node: process.version, n: count - 3, results }, null, 2));
} finally {
  await Promise.all(clients.map(client => client.close()));
}
