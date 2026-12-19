import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { loadFull } from './voice.mjs';
import { languageList } from './cuewise.mjs';

const model = 'runs/full-v096/candidate/cuewise-full.onnx';
const python = process.env.PYTHON || '.venv-train/bin/python';
const info = { languages: ['eng','hin','tam'],
  language_aliases: { en:'eng', hi:'hin', ta:'tam', english:'eng', hindi:'hin', tam:'tam' } };

test('language hints use graph order without duplicate votes', () => {
  assert.deepEqual(languageList(info, ['HI-IN','English','hi','ta_IN','tam']), ['eng','hin','tam']);
  for (const bad of [[], 'hi', [null], ['ta-'], ['English-FR'], ['constructor'], ['xx'], ['hi',false]]) {
    assert.throws(() => languageList(info, bad), /languages|language/);
  }
});

test('per-call and per-read languages leave every other score alone', { skip: !existsSync(model) }, async () => {
  const service = await loadFull({ python, model, languages:['hi-IN','en'], threads:2 });
  const a = service.call(), b = service.call({languages:['de']});
  try {
    const audio = Buffer.alloc(32000);
    for (let i=0; i<16000; i++) audio.writeInt16LE(Math.round(Math.sin(i/6)*5000),2*i);
    const [normal, german] = await Promise.all([a.predict(audio), b.predict(audio)]);
    const french = await a.predict(audio,{languages:['fr-FR']});
    const all = await b.predict(audio,{languages:null});
    assert.ok(['eng','hin'].includes(normal.cue.language));
    assert.equal(french.cue.language,'fra');
    assert.equal(german.cue.language,'deu');
    assert.equal(all.cue.unrestricted_language,undefined);
    for (const {cue} of [normal,german,french]) {
      assert.equal(cue.unrestricted_language,all.cue.language);
      assert.equal(cue.unrestricted_language_probability,all.cue.language_probability);
      assert.equal(cue.outside_language_list, cue.language !== all.cue.language);
      for (const key of [...service.info.heads,...service.info.skills,'action','reply_after_ms']) {
        assert.equal(cue[key],all.cue[key],key);
      }
    }
    await assert.rejects(a.predict(audio,{languages:['ta']}), /Unsupported language/);
    assert.throws(() => service.call({languages:[]}), /languages/);
  } finally { a.close(); b.close(); await service.close(); }
});

test('stream state is isolated and cleared across playback boundaries', { skip: !existsSync(model) }, async () => {
  const service = await loadFull({ python, model, threads:2, parallel:2 });
  const a = service.live({detector:'legacy'}), b = service.live({detector:'room'});
  try {
    assert.throws(() => service.live(), /support/);
    assert.throws(() => service.live({detector:'legacy', reads:[400]}),/Expected/);
    const x = Buffer.alloc(640);
    await a.prime(Buffer.alloc(16000));
    await assert.rejects(a.prime(x), /empty/);
    await assert.rejects(b.push(x,{agentSpeaking:true}),/matching/);
    const opt = {agentSpeaking:true, agentAudio:x};
    const first = a.push(x,opt);
    await assert.rejects(a.push(x,opt), /Await/);
    assert.deepEqual(await first,[]);
    const [v,w] = await Promise.all([a.push(x,opt),b.push(Buffer.alloc(1024))]);
    assert.equal(v[0].at_ms,32);
    assert.equal(v[0].action,'ignore');
    assert.equal(w[0].at_ms,32);
    assert.equal(w[0].action,'wait');
    assert.equal((await a.push(Buffer.alloc(1024)))[0].at_ms,72);
    await a.close();
    await assert.rejects(a.push(x), /closed/);
    assert.equal((await b.push(Buffer.alloc(1024)))[0].at_ms,64);
  } finally { await Promise.all([a.close(),b.close()]); await service.close(); }
});
