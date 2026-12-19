// Feed 16 kHz PCM16, compare with Python on the same packet boundaries.
import { performance } from 'node:perf_hooks';
import { loadFull } from './voice.mjs';

const parts = [];
let size = 0;
for await (const chunk of process.stdin) {
  size += chunk.length;
  if (size > 32000 * 60) throw new RangeError('At most 60 s of audio');
  parts.push(chunk);
}
const pcm = Buffer.concat(parts);
if (pcm.length < 1024 * 12 || pcm.length % 1024) throw new Error('Need whole 32 ms packets');
const voice = await loadFull({ python: process.env.PYTHON || '.venv-train/bin/python' });
const packets = [], timing = [];
try {
  for (const withRef of [false, true]) {
    const call = voice.call(), ms = [], predictions = [];
    try {
      for (let i = 0; i < pcm.length; i += 1024) {
        const packet = pcm.subarray(i, i + 1024);
        const start = performance.now();
        const result = await call.vad(packet, withRef ? packet : undefined);
        if (i >= 10240) ms.push(performance.now() - start);
        predictions.push(result);
      }
      ms.sort((a,b) => a - b);
      const quantile = q => ms[Math.ceil(q * ms.length) - 1];
      timing.push({ withRef, n: ms.length, p50_ms: quantile(.50), p95_ms: quantile(.95), max_ms: ms.at(-1) });
      packets.push(predictions);
    } finally {
      call.close();
    }
  }
  console.log(JSON.stringify({ timing, packets }));
} finally {
  await voice.close();
}
