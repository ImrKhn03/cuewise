// Feed eval/node_windows.py over stdin. Time independent calls sharing one warmed worker.
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';
import { cpus } from 'node:os';
import { loadFull } from './voice.mjs';

const windows = [];
for await (const line of createInterface({ input: process.stdin })) {
  if (windows.length >= 131) throw new Error('Expected 131 windows');
  windows.push(Buffer.from(line, 'base64'));
}
if (windows.length !== 131) throw new Error('Expected three warmups and 128 windows');
const threads = Number(process.env.THREADS || 4);
const parallel = Number(process.env.PARALLEL || 1);
const count = Number(process.env.WINDOW_COUNT || 128);
if (!Number.isInteger(count) || count < 8 || count > 128 || count % 8) {
  throw new RangeError('WINDOW_COUNT must be a multiple of eight from 8 to 128');
}
const voice = await loadFull({ python: process.env.PYTHON || '.venv-train/bin/python', threads,
  model: process.env.FULL_MODEL, parallel });
const calls = Array.from({ length: 8 }, () => voice.call());
const results = {};
try {
  for (const pcm of windows.splice(0, 3)) await calls[0].predict(pcm, { silenceMs: 200 });
  windows.length = count;
  for (const n of [1, 4, 8]) {
    const times = [];
    const start = performance.now();
    for (let i = 0; i < windows.length; i += n) {
      const arrival = performance.now();
      await Promise.all(calls.slice(0, n).map(async (call, j) => {
        const result = await call.predict(windows[i + j], { silenceMs: 200 });
        if (!result || result.noAudio || !Number.isFinite(result.inference_ms)) throw new Error('Missing result');
        times.push(performance.now() - arrival);
      }));
    }
    const elapsed = performance.now() - start;
    times.sort((a, b) => a - b);
    results[n] = { p50_ms: +times[count / 2 - 1].toFixed(2), p95_ms: +times[Math.ceil(.95 * count) - 1].toFixed(2),
      requests_per_second: +(count * 1000 / elapsed).toFixed(2) };
  }
  console.log(JSON.stringify({ cpu: cpus()[0].model, threads, parallel, n: windows.length,
    node: process.version, workers: 1, results }, null, 2));
} finally {
  for (const call of calls) call.close();
  await voice.close();
}
