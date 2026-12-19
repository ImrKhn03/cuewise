// Compare two equally-used warm workers. One call per model per window.
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';
import { cpus, homedir, loadavg } from 'node:os';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { loadCuewise } from './cuewise.mjs';

const python = process.env.PYTHON || '.venv-train/bin/python';
const mode = process.argv[2];
const reverse = Number(process.argv[3]);
if (!['pause', 'raw', 'late'].includes(mode) || ![0, 1].includes(reverse)) throw new Error('Expected mode and round');
const paths = {
  reference: mode === 'late' ? 'runs/full-v096/candidate/cuewise-full.onnx' :
    homedir() + '/.cache/cuewise/smart-turn-v3.2.onnx',
  full: process.env.FULL_MODEL || 'runs/full-v097/candidate/cuewise-full.onnx',
};
const threads = Number(process.env.THREADS || 4);
const clients = {}, hashes = {}, times = { full: [], reference: [] };
const digest = createHash('sha256');
const buffers = [];
for await (const line of createInterface({ input: process.stdin })) {
  if (buffers.length === 131) throw new Error('Too many audio windows');
  const x = Buffer.from(line, 'base64');
  if (x.length !== 256000) throw new Error('Unexpected audio size');
  buffers.push(x);
  digest.update(x);
}
if (buffers.length !== 131) throw new Error('Expected three warmups and 128 windows');
const startLoad = loadavg()[0];
try {
  for (const [k, model] of Object.entries(paths)) {
    hashes[k] = createHash('sha256').update(readFileSync(model)).digest('hex');
    clients[k] = await loadCuewise({ python, model, threads });
  }
  for (const [i, x] of buffers.entries()) {
    const pcm = Buffer.from(x);
    const opts = { silenceMs: 200, rawEchoWhenSilent: mode !== 'pause' };
    if (mode === 'late') {
      const agentAudio = buffers[(i+7)%buffers.length];
      // 100 ms digital echo. Only timing is measured on this buffer.
      for (let j=3200; j<pcm.length; j+=2) {
        pcm.writeInt16LE(Math.trunc((pcm.readInt16LE(j)+agentAudio.readInt16LE(j-3200))/2),j);
      }
      Object.assign(opts,{ agentAudio, agentSpeaking:true, overlapMs:800, silenceMs:0 });
    }
    const scores = {};
    for (const k of (i+reverse)%2 === 0 ? ['reference','full'] : ['full','reference']) {
      const start = performance.now();
      const response = await clients[k].predict(pcm,opts);
      const elapsed = performance.now()-start;
      scores[k] = response.cue;
      if (!Number.isFinite(response.cue.end_of_turn)) throw new Error('Missing prediction');
      if (i>=3) times[k].push(elapsed);
    }
    if (clients.full.info.languages.length !== 48 || !clients.full.info.languages.includes(scores.full.language)) {
      throw new Error('Expected a label from the 48-language model');
    }
    for (const field of ['end_of_turn','will_continue','backchannel','barge_in','language_probability',
      'noise','phone_line','speaking_rate','sentence_complete','echo','voice_activity']) {
      if (mode==='pause' && field==='echo') continue;
      if (!Number.isFinite(scores.full[field])) throw new Error('Missing ' + field);
      if (mode==='late' && !['barge_in','backchannel','echo','language_probability'].includes(field) && scores.full[field]!==scores.reference[field]) {
        throw new Error('Changed protected output ' + field);
      }
    }
  }
  const wins = times.full.filter((ms,i)=>ms<times.reference[i]).length;
  const results = {};
  for (const [k,values] of Object.entries(times)) {
    const sorted = [...values].sort((a,b)=>a-b);
    results[k]={ p50_ms:+((sorted[63]+sorted[64])/2).toFixed(3), p95_ms:+sorted[121].toFixed(3),
      samples_ms: values.map(t => +t.toFixed(4)) };
  }
  console.log(JSON.stringify({ mode, cpu:cpus()[0].model, node:process.version, threads, n:128, reverse, hashes,
    inputs:digest.digest('hex'), results, wins, one_minute_load:[startLoad,loadavg()[0]] }, null, 2));
} finally {
  await Promise.all(Object.values(clients).map(client=>client.close()));
}
