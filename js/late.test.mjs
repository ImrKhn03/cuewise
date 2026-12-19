import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { loadFull } from './voice.mjs';

const model = 'runs/full-v096/candidate/cuewise-full.onnx';
test('Full keeps the late correction and room guard opt-in', { skip: !existsSync(model) }, async () => {
  const service = await loadFull({model, threads:2, python:process.env.PYTHON || '.venv-train/bin/python'});
  const call = service.call();
  const guarded = service.call({roomGuard:true});
  try {
    assert.throws(()=>service.call({roomGuard:1}),/roomGuard/);
    const pcm = Buffer.alloc(256000), agentAudio = Buffer.alloc(256000);
    for (let i=0;i<128000;i++) {
      pcm.writeInt16LE(Math.trunc(Math.sin(i/9)*6000*Math.cos(i/812)),2*i);
      agentAudio.writeInt16LE(Math.trunc(Math.cos(i/5)*4000*Math.sin(i/347)),2*i);
    }
    const opts={agentAudio,agentSpeaking:true};
    const read = async overlapMs => (await call.predict(pcm,{...opts,overlapMs})).cue;
    const before=await read(799), exact=await read(800), after=await read(801);
    assert.notEqual(exact.barge_in,before.barge_in);
    assert.equal(after.barge_in,before.barge_in);
    for (const k of ['end_of_turn','will_continue','voice_activity','echo','phone_line','noise','language',
      'language_probability','speaking_rate','sentence_complete']) assert.equal(before[k],exact[k],k);
    const frame = pcm.subarray(0,1024);
    assert.equal((await guarded.vad(frame,frame)).at_ms,32);
    assert.equal((await call.vad(frame)).at_ms,32);
  } finally {
    guarded.close(); call.close(); await service.close();
  }
});
