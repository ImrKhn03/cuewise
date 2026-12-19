import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { loadFull, DraftTracker, ReviewedRecording, suggestedSettings } from './voice.mjs';
import { loadCuewise } from './cuewise.mjs';

const model = fileURLToPath(new URL('../runs/full-v097/candidate/cuewise-full.onnx', import.meta.url));
const python = process.env.PYTHON || '.venv-train/bin/python';
const options = { model, python, threads: 2, parallel: 2 };
const check = { skip: !existsSync(model) };

function tone(n, period = 9) {
  const x = Buffer.alloc(2*n);
  for (let i=0; i<n; i++) x.writeInt16LE(Math.round(Math.sin(i/period)*6000*Math.cos(i/812)),2*i);
  return x;
}

test('each engine, call and read keeps its own language list and turn profile', check, async () => {
  const e = await loadFull({ ...options, languages:['en','ta-IN'], turnProfile:'indic' });
  const a = e.call(), b = e.call({ languages:['hi'], turnProfile:'general' });
  try {
    const buf=tone(16000);
    assert.equal(e.info.languages.length,48);
    assert.deepEqual(e.info.turn_profiles,['general','indic']);
    assert.equal(e.info.barge_in_threshold,.5);
    const [indic,base]=await Promise.all([a.predict(buf), b.predict(buf)]);
    const normal=await a.predict(buf,{languages:null,turnProfile:'general'});
    assert.ok(['eng','tam'].includes(indic.cue.language));
    assert.equal(base.cue.language,'hin');
    assert.equal(normal.cue.unrestricted_language,undefined);
    assert.equal(indic.cue.unrestricted_language,normal.cue.language);
    assert.equal(base.cue.end_of_turn,normal.cue.end_of_turn);
    for (const k of ['barge_in','backchannel','will_continue',...e.info.skills]) {
      assert.equal(base.cue[k],indic.cue[k],k);
    }
    assert.throws(()=>e.live({turnProfile:'auto'}),/profile/);
    assert.throws(()=>e.live({reads:[500,700]}),/500/);
    assert.throws(()=>e.live({languages:['not-a-language']}),/Unsupported/);
    assert.equal((await a.predict(Buffer.alloc(1024))).noAudio,true);
    await assert.rejects(b.predict(buf,{silenceMs:Infinity}),/silence/);
  } finally {
    a.close(); b.close(); await e.close();
  }
});

test('a busy or invalid packet cannot advance another stream', check, async () => {
  const e=await loadFull(options);
  const s=e.live({languages:['ta_IN']}), t=e.live({languages:['en']});
  const half=Buffer.alloc(512), frame=Buffer.alloc(1024);
  try {
    const pending=s.push(half);
    await assert.rejects(s.push(half),/previous packet/);
    assert.deepEqual(await pending,[]);
    await assert.rejects(s.prime(half),/empty stream/);
    await assert.rejects(s.push(frame,{agentSpeaking:true}),/matching/);
    await assert.rejects(s.push(frame,{agentAudio:half}),/matching/);
    await assert.rejects(s.push(Buffer.alloc(2050)),/1024/);
    const [a,b]=await Promise.all([s.push(half),t.push(frame)]);
    assert.equal(a[0].at_ms,32);
    assert.equal(b[0].at_ms,32);
    const pendingEnd=t.push(frame);
    await t.close();
    assert.equal((await pendingEnd)[0].at_ms,64);
    await assert.rejects(t.push(half),/closed/);
    assert.equal((await s.push(frame))[0].at_ms,64);
  } finally {
    await Promise.all([s.close(),t.close()]); await e.close();
  }
});

test('all eleven outputs are available on a full read and timed live decisions use the configured profile', check, async () => {
  const e=await loadCuewise({ ...options, languages:['ta'],turnProfile:'indic' });
  const x=tone(48000), ref=tone(48000,5);
  const s=e.live({ detector:'legacy' });
  try {
    assert.equal(e.info.live_playback,true);
    const {cue}=await e.predict(x);
    for (const k of [...e.info.skills,...e.info.heads,'language_probability']) {
      assert.equal(Number.isFinite(cue[k]),true,k);
    }
    assert.equal(cue.language,'tam');
    const prior=x.subarray(0,32000), played=ref.subarray(0,32000);
    await s.prime(prior,played);
    let reads=0;
    for (let p=32000; p+2048<=x.length; p+=2048) {
      const batch=await s.push(x.subarray(p,p+2048),{agentSpeaking:true,agentAudio:ref.subarray(p,p+2048)});
      for (const event of batch) if (event.cue) {
        const n=32000+32*event.audio_end_ms;
        const actual=await e.predict(x.subarray(0,n),{agentAudio:ref.subarray(0,n),
          agentSpeaking:true,overlapMs:event.read_ms});
        assert.equal(event.cue.language,'tam');
        for (const k of [...e.info.heads,...e.info.skills,'action','language_probability']) {
          assert.equal(event.cue[k],actual.cue[k],k);
        }
        assert.ok(event.at_ms-event.audio_end_ms>=0 && event.at_ms-event.audio_end_ms<32);
        reads++;
      }
    }
    assert.ok(reads>0,'expected at least one timed read');
  } finally { await s.close(); await e.close(); }
});

test('draft cancellation, provider timing and timed private audio work across scripts', () => {
  const d=new DraftTracker();
  const cue={action:'wait',will_continue:.15,sentence_complete:.95};
  assert.equal(d.update('कल दो',cue),'wait');
  assert.equal(d.update('कल   दो',cue),'start');
  assert.equal(d.update('कल तीन',cue),'cancel');
  assert.equal(d.update('कल तीन',cue),'start');
  assert.equal(d.update('कल तीन',{action:'end_turn'},true),'use');
  const r=new ReviewedRecording();
  const words=['नमस्ते','१२','என்','Élodie'].map((text,i)=>({text,start:i/10,end:(i+1)/10}));
  const pcm=Buffer.alloc(12800,1);
  r.push(pcm);
  const x=Buffer.concat([r.release(.15,words,{sensitive:[3],bleep:['என்'],paddingMs:0}),r.release(.4,[])]);
  assert.deepEqual(x.subarray(0,3200),pcm.subarray(0,3200));
  assert.deepEqual(x.subarray(3200,6400),Buffer.alloc(3200));
  assert.ok(x.readInt16LE(6408)>3000);
  assert.deepEqual(x.subarray(9600),Buffer.alloc(3200));
  assert.equal(suggestedSettings(words,'digits').stt_end_of_turn_ms,700);
  r.close();
});
