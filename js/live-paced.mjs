// Wall-clock replay of buffered PCM16. Only synchronized audio and playback state reach Cuewise.
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';
import { setTimeout as delay } from 'node:timers/promises';
import { cpus, loadavg } from 'node:os';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { loadFull } from './voice.mjs';

function hash(bytes) { return createHash('sha256').update(bytes).digest('hex'); }
function round(x) { return +x.toFixed(3); }
function stats(x) {
  if (!x.length) return { n: 0 };
  const v = [...x].sort((a,b) => a-b);
  return { n: x.length, median: round((v[(v.length-1)>>1]+v[v.length>>1])/2),
    p95: round(v[Math.ceil(v.length*.95)-1]), max: round(v.at(-1)), over32: v.filter(t => t>32).length };
}
const model = process.env.FULL_MODEL || 'runs/full-v097/candidate/cuewise-full.onnx';
const python = process.env.PYTHON || '.venv-train/bin/python';
const threads = Number(process.env.THREADS || 4);
const paced = !process.argv.includes('--smoke');
const items = [];
for await (const line of createInterface({input:process.stdin})) {
  const {key, warm, mic, ref} = JSON.parse(line);
  const x = Buffer.from(mic, 'base64'), y = Buffer.from(ref, 'base64');
  if (x.length!==y.length || !Number.isSafeInteger(warm) || warm<1 || warm>128000 ||
      x.length<=2*warm || x.length>480000 || items.length>=128) throw new Error('Invalid episode');
  items.push({key, warm:2*warm, x,y});
}
if (!items.length) throw new Error('No audio');
const engine = await loadFull({model, python, threads, languages:['en-IN','hi-IN','ta-IN']});
const episodes = [], processing = [], jitter = [], completion = [], vad = [], reads = [], due = [];
const startLoad = loadavg()[0];
try {
  for (const {key,warm,x,y} of items) {
    const starts = [], decisions = [];
    const s = engine.live({detector:'adaptive'});
    try {
      await s.prime(x.subarray(0,warm), y.subarray(0,warm));
      const start = performance.now();
      for (let i=warm; i<x.length; i+=1024) {
        const end = Math.min(i+1024,x.length);
        const at = (end-warm)/32;
        const deadline = start+at;
        if (paced) {
          while (performance.now()<deadline) await delay(Math.max(1,Math.floor(deadline-performance.now())));
        }
        const sent = performance.now();
        const events = await s.push(x.subarray(i,end),{agentAudio:y.subarray(i,end),agentSpeaking:true});
        const done = performance.now();
        if (end-i<1024) {
          if (events.length) throw new Error('Partial packet emitted an event');
          continue;
        }
        if (events.length!==1 || events[0].at_ms!==at) throw new Error('Packet clock mismatch');
        const event=events[0];
        processing.push(done-sent);
        jitter.push(sent-deadline);
        completion.push(done-deadline);
        if (event.event==='speech_start') starts.push(at-64);
        if (event.cue) {
          if (event.audio_end_ms!==event.onset_ms+event.read_ms ||
              event.audio_end_ms>at || at-event.audio_end_ms>=32) throw new Error('Non-causal read');
          reads.push(done-sent);
          due.push(done-start-event.audio_end_ms);
          decisions.push({start:event.onset_ms,at,ms:event.read_ms,stop:event.action==='interrupt',
            p:event.cue.barge_in,echo:event.cue.echo,wall:round(done-start)});
        } else vad.push(done-sent);
      }
    } finally { await s.close(); }
    episodes.push({key,hash:hash(Buffer.concat([x,y])),starts,decisions});
  }
} finally { await engine.close(); }
console.log(JSON.stringify({model:hash(readFileSync(model)),source:hash(readFileSync(new URL(import.meta.url))),
  paced,cpu:cpus()[0].model,node:process.version,threads,n:items.length,
  load:[startLoad,loadavg()[0]],timing:{packet_ms:stats(processing),vad_only_ms:stats(vad),
  read_ms:stats(reads),arrival_lag_ms:stats(jitter),completion_lag_ms:stats(completion),
  read_after_audio_deadline_ms:stats(due)},episodes},null,2));
