// Two warm workers, one request per model per window. All Full outputs enabled.
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';
import { homedir, loadavg } from 'node:os';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { loadCuewise } from './cuewise.mjs';

const python = process.env.PYTHON || '.venv-train/bin/python';
const paths = { smart: homedir() + '/.cache/cuewise/smart-turn-v3.2.onnx',
  full: 'runs/full-v095/candidate/cuewise-full.onnx' };
const threads = 4;
const clients = {}, hashes = {}, times = { full: [], smart: [] };
const digest = createHash('sha256');
const buffers = [];
for await (const line of createInterface({ input: process.stdin })) {
  if (buffers.length === 131) throw new Error('Too many audio windows');
  buffers.push(Buffer.from(line, 'base64'));
}
if (buffers.length !== 131) throw new Error('Expected three warmups and 128 windows');
const startLoad = loadavg()[0];
try {
  for (const [k, model] of Object.entries(paths)) {
    hashes[k] = createHash('sha256').update(readFileSync(model)).digest('hex');
    clients[k] = await loadCuewise({ python, model, threads });
  }
  const reverse = Number(process.env.REVERSE || 0);
  for (const [i, pcm] of buffers.entries()) {
    digest.update(pcm);
    for (const k of (i + reverse) % 2 === 0 ? ['smart','full'] : ['full','smart']) {
      const start = performance.now();
      const response = await clients[k].predict(pcm, { silenceMs: 200, rawEchoWhenSilent: true });
      const elapsed = performance.now() - start;
      const cue = response.cue;
      if (!Number.isFinite(cue.end_of_turn)) throw new Error('Missing prediction');
      if (k === 'full' && (!cue.language || !['end_of_turn','will_continue','backchannel','barge_in','language_probability',
        'noise','phone_line','speaking_rate','sentence_complete','echo','voice_activity'].every(s => Number.isFinite(cue[s])))) {
        throw new Error('Missing Full output');
      }
      if (i >= 3) times[k].push(elapsed);
    }
  }
  const wins = times.full.filter((ms,i) => ms < times.smart[i]).length;
  const results = {};
  for (const [k, values] of Object.entries(times)) {
    values.sort((a,b) => a-b);
    results[k] = { p50_ms: +values[63].toFixed(3), p95_ms: +values[121].toFixed(3) };
  }
  console.log(JSON.stringify({ threads, n:128, reverse, hashes, inputs:digest.digest('hex'), results, wins,
    one_minute_load:[startLoad,loadavg()[0]] }, null, 2));
} finally {
  await Promise.all(Object.values(clients).map(client => client.close()));
}
