// Feed eval/node_windows.py to compare one warm worker per model under synchronous load.
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';
import { cpus, homedir, loadavg } from 'node:os';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { loadCuewise } from './cuewise.mjs';

const windows = [];
const inputs = createHash('sha256');
for await (const line of createInterface({input:process.stdin})) {
  const pcm = Buffer.from(line,'base64');
  if (windows.length>=131 || pcm.length!==256000) throw new Error('Unexpected window');
  windows.push(pcm);
  inputs.update(pcm);
}
if (windows.length!==131) throw new Error('Expected three warmups and 128 windows');
const threads = Number(process.env.THREADS || 4), parallel = Number(process.env.PARALLEL || 1);
const reverse = Number(process.argv[2] || 0);
if (![0,1].includes(reverse)) throw new Error('Unknown round');
const paths = {full:process.env.FULL_MODEL || 'runs/full-v097/candidate/cuewise-full.onnx',
  reference:homedir()+'/.cache/cuewise/smart-turn-v3.2.onnx'};
const python = process.env.PYTHON || '.venv-train/bin/python';
const results = {}, clients = {}, hashes = {};
const opts = {silenceMs:200,rawEchoWhenSilent:true};
const startLoad = loadavg()[0];
const all = ['end_of_turn','will_continue','backchannel','barge_in','language_probability','noise',
  'phone_line','speaking_rate','sentence_complete','echo','voice_activity'];
function distribution(values) {
  const a = [...values].sort((x,y)=>x-y);
  return {p50_ms:+((a[63]+a[64])/2).toFixed(3),p95_ms:+a[121].toFixed(3),max_ms:+a[127].toFixed(3)};
}
try {
  for (const [key,model] of Object.entries(paths)) {
    hashes[key] = createHash('sha256').update(readFileSync(model)).digest('hex');
    const c = clients[key] = await loadCuewise({model,python,threads,parallel});
    for (let j=0;j<3;j++) await c.predict(windows[j],opts);
  }
  const cases = windows.slice(3);
  for (const n of [1,4,8]) {
    const time = {full:[],reference:[]}, service = {full:[],reference:[]}, elapsed = {full:0,reference:0};
    for (let i=0; i<128; i+=n) {
      const batch = cases.slice(i,i+n);
      for (const key of ((i/n+reverse)%2 ? ['reference','full'] : ['full','reference'])) {
        const start = performance.now();
        await Promise.all(batch.map(async pcm => {
          const {cue} = await clients[key].predict(pcm,opts);
          time[key].push(performance.now()-start);
          const fields = key==='full' ? all : ['end_of_turn'];
          if (!fields.every(k=>Number.isFinite(cue[k])) || !Number.isFinite(cue.inference_ms)) {
            throw new Error('Missing scores or timing');
          }
          service[key].push(cue.inference_ms);
        }));
        elapsed[key] += performance.now()-start;
      }
    }
    results[n] = {};
    for (const key of Object.keys(paths)) {
      results[n][key]={...distribution(time[key]),inference:distribution(service[key]),
        requests_per_second:+(128000/elapsed[key]).toFixed(2)};
    }
  }
  console.log(JSON.stringify({cpu:cpus()[0].model,node:process.version,threads,parallel,n:128,reverse,
    inputs:inputs.digest('hex'),hashes,workers_per_model:1,results,load:[startLoad,loadavg()[0]]},null,2));
} finally { await Promise.all(Object.values(clients).map(c=>c.close())); }
