// Offline only. Both mono 16 kHz signed PCM16 LE files must start on the same sample.
import { open } from 'node:fs/promises';
import { loadFull } from './voice.mjs';

const [mic, playback, sample] = process.argv.slice(2);
const onset = Number(sample);
if (!mic || !playback || !/^\d+$/.test(sample ?? '') || !Number.isSafeInteger(onset) ||
    onset < 0 || !Number.isSafeInteger(2*(onset+12800))) {
  throw new Error('Usage: node js/check-overlap.mjs mic.pcm playback.pcm onset_sample');
}
const start = Math.max(0,onset-120000);
const count = onset+12800-start;
async function segment(path) {
  const file=await open(path,'r');
  try {
    const {size}=await file.stat();
    if (size%2 || size<2*(start+count)) throw new Error('Missing PCM16 samples through 800 ms');
    const data=Buffer.alloc(2*count);
    for (let read=0; read<data.length;) {
      const {bytesRead}=await file.read(data,read,data.length-read,2*start+read);
      if (!bytesRead) throw new Error('Truncated PCM16 file');
      read+=bytesRead;
    }
    return {data,size};
  } finally {
    await file.close();
  }
}

const [x,y]=await Promise.all([segment(mic),segment(playback)]);
if (x.size!==y.size) throw new Error('Expected synchronized channels of equal length');
const voice=await loadFull({model:'runs/full-v096/candidate/cuewise-full.onnx',
  python:process.env.PYTHON || '.venv-train/bin/python',threads:4});
const call=voice.call();
try {
  const results=[];
  for (const overlapMs of [500,800]) {
    const end=2*(onset-start+overlapMs*16);
    const from=Math.max(0,end-256000);
    const agentAudio=y.data.subarray(from,end);
    if (!agentAudio.some(b => b!==0)) throw new Error('No playback reference at this read');
    const result=await call.predict(x.data.subarray(from,end),{agentSpeaking:true,agentAudio,overlapMs});
    results.push({overlapMs,action:result.action,barge_in:result.cue.barge_in,
      echo:result.cue.echo,inference_ms:result.inference_ms,noAudio:!!result.noAudio});
  }
  console.log(JSON.stringify({reads:results,first_interrupt_ms:
    results.find(r=>r.action==='interrupt')?.overlapMs ?? null},null,2));
} finally {
  call.close();
  await voice.close();
}
