// Node example. Use --demo for a wiring check, or pipe mono 16 kHz PCM16 to stdin.
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { loadFull } from './voice.mjs';

const local = path => fileURLToPath(new URL(path, import.meta.url));
const model = process.env.FULL_MODEL || (existsSync(local('../cuewise-full.onnx')) ?
  local('../cuewise-full.onnx') : local('../runs/full-v097/candidate/cuewise-full.onnx'));
const python = process.env.PYTHON || [local('../.venv-train/bin/python'),local('../.venv/bin/python')].find(existsSync) || 'python3';
const languages = process.env.LANGUAGES?.split(',').map(x=>x.trim());
const turnProfile = process.env.TURN_PROFILE || 'general';
const demo = process.argv.includes('--demo');
let pcm = Buffer.alloc(0);
if (demo) {
  // Synthetic tones only check the API. Their class probabilities have no linguistic meaning.
  pcm = Buffer.alloc(64000);
  for (let i=0; i<32000; i++) pcm.writeInt16LE(Math.round(5000*Math.sin(i/11)*Math.cos(i/1150)),i*2);
} else {
  if (process.stdin.isTTY) throw new Error('Pass --demo, or pipe signed little-endian mono PCM16 at 16 kHz');
  for await (const chunk of process.stdin) pcm=Buffer.concat([pcm,chunk]).subarray(-249600);
  if (!pcm.length || pcm.length%2) throw new Error('Expected nonempty PCM16 input');
}
const engine = await loadFull({model,python,threads:4,languages,turnProfile});
const call = engine.call();
const s = engine.live();
try {
  let starts=0, ends=0;
  const audio=Buffer.concat([pcm, Buffer.alloc(6400)]);
  for (let i=0;i<audio.length;i+=1024) {
    const events=await s.push(audio.subarray(i,i+1024));
    for (const e of events) {
      if (e.event==='speech_start') starts++;
      if (e.event==='speech_end') ends++;
    }
  }
  const output=await call.predict(audio,{silenceMs:200,rawEchoWhenSilent:true});
  if (!output || output.noAudio) throw new Error('No microphone signal');
  const fields=['end_of_turn','will_continue','barge_in','echo','backchannel','language',
    'phone_line','noise','speaking_rate','sentence_complete','voice_activity'];
  for (const k of fields) {
    if (k==='language' ? !engine.info.languages.includes(output.cue[k]) : !Number.isFinite(output.cue[k])) {
      throw new Error('Missing model output '+k);
    }
  }
  console.log(JSON.stringify({input:demo?'tone for API verification only':'last 7.8 s plus 200 ms pause',
    model,outputs:fields.length,language_count:engine.info.languages.length,turnProfile,
    barge_in_threshold:engine.info.barge_in_threshold,vad:{starts,ends},
    echo_note:'No playback provided. Ignore the raw echo score.',cue:output.cue},null,2));
} finally {
  call.close();
  try { await s.close(); } finally { await engine.close(); }
}
