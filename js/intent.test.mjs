import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { loadFull } from './voice.mjs';

const paths = ['full-v094/timed', 'full-v095/candidate', 'full-v095/conservative']
  .map(folder => 'runs/' + folder + '/cuewise-full.onnx');

test('Pipecat transfers only affect the explicit 500 ms interruption read', {
  skip: !paths.every(p => existsSync(p)),
}, async () => {
  const pcm = Buffer.alloc(256000);
  const agentAudio = Buffer.alloc(256000);
  for (let i = 0; i < 128000; i++) {
    const ref = Math.sin(.017 * i) * Math.cos(i * .00121) * 7200;
    const near = Math.cos(i * .037) * (i >= 120000 ? 5000 : 200);
    agentAudio.writeInt16LE(Math.round(ref), i * 2);
    pcm.writeInt16LE(Math.round(near + .25 * ref), i * 2);
  }
  const results = [];
  for (const model of paths) {
    const service = await loadFull({ python: process.env.PYTHON || '.venv-train/bin/python', model, threads: 2 });
    const call = service.call();
    try {
      const opts = { agentAudio, agentSpeaking: true };
      const cues = [];
      for (const cfg of [{ ...opts, overlapMs: 300 }, { ...opts, overlapMs: 500 }, { agentSpeaking: true, overlapMs: 500 }]) {
        const { cue } = await call.predict(pcm, cfg);
        delete cue.inference_ms;
        cues.push(cue);
      }
      results.push(cues);
    } finally {
      call.close();
      await service.close();
    }
  }
  for (const v of results.slice(1)) {
    const parent = results[0];
    assert.deepEqual(v[0], parent[0]);
    assert.deepEqual(v[2], parent[2]);
    assert.notEqual(v[1].barge_in, parent[1].barge_in);
    for (const key of ['end_of_turn', 'will_continue', 'language', 'language_probability', 'echo',
      'noise', 'sentence_complete', 'phone_line', 'speaking_rate', 'voice_activity']) {
      assert.equal(v[1][key], parent[1][key], key);
    }
  }
});
