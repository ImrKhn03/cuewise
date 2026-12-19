// Pipe eval/node_windows.py here after activating the training environment.
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';
import { cpus, homedir, loadavg } from 'node:os';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { loadFull } from './voice.mjs';
import { loadCuewise } from './cuewise.mjs';

const python = process.env.PYTHON || '.venv-train/bin/python';
const threads = Number(process.env.THREADS || 4);
let reference, prior, priorCall;
const stats = { smart: [], full: [], full_playback: [] };
const digest = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const inputDigest = createHash('sha256');
const hashes = { smart: digest(homedir() + '/.cache/cuewise/smart-turn-v3.2.onnx') };
if (process.env.FULL_MODEL) hashes.full = digest(process.env.FULL_MODEL);
if (process.env.PRIOR_FULL) hashes.prior = digest(process.env.PRIOR_FULL);
if (process.env.CHECK_RAW === '1') stats.raw = [];
if (process.env.CHECK_INTENT === '1') {
  if (!process.env.PRIOR_FULL) throw new Error('Set PRIOR_FULL for the paired 500 ms check');
  stats.timed = [];
  stats.prior_timed = [];
}
let count = 0;
const startLoad = loadavg()[0];
const scores = ['end_of_turn', 'will_continue', 'barge_in', 'backchannel', 'language_probability',
  'phone_line', 'noise', 'speaking_rate', 'sentence_complete', 'voice_activity'];
const voice = await loadFull({ python, threads, model: process.env.FULL_MODEL });
const call = voice.call();
try {
  reference = await loadCuewise({ python, threads, model: homedir() + '/.cache/cuewise/smart-turn-v3.2.onnx' });
  if (process.env.PRIOR_FULL) {
    prior = await loadFull({ python, threads, model: process.env.PRIOR_FULL });
    priorCall = prior.call();
    stats.prior = [];
  }
  const windows = [];
  for await (const line of createInterface({ input: process.stdin })) {
    if (windows.length >= 131) throw new Error('Expected at most 131 windows');
    windows.push(Buffer.from(line, 'base64'));
  }
  if (windows.length < 5) throw new Error('Missing audio');
  for (const pcm of windows) {
    inputDigest.update(pcm);
    // A different eight-second buffer approximates playback traffic for timing only.
    const agentAudio = windows[(count + 7) % windows.length];
    const runs = [
      ['smart', () => reference.predict(pcm, { silenceMs: 200 })],
      ['full', () => call.predict(pcm, { silenceMs: 200 })],
      ['full_playback', () => call.predict(pcm, { agentSpeaking: true, agentAudio })],
    ];
    if (priorCall) runs.push(['prior', () => priorCall.predict(pcm, { silenceMs: 200 })]);
    if (stats.raw) runs.push(['raw', () => call.predict(pcm, { silenceMs: 200, rawEchoWhenSilent: true })]);
    if (stats.timed) {
      // Mix known delayed playback before starting either timer. This exercises
      // the filter on realistic buffer sizes. No intent labels are inferred.
      const mixed = Buffer.from(pcm);
      for (let j = 3200; j < mixed.length; j += 2) {
        const v = (pcm.readInt16LE(j) + agentAudio.readInt16LE(j - 3200)) / 2;
        mixed.writeInt16LE(Math.trunc(v), j);
      }
      const opts = { agentSpeaking: true, agentAudio, overlapMs: 500 };
      runs.push(['timed', () => call.predict(mixed, opts)], ['prior_timed', () => priorCall.predict(mixed, opts)]);
    }
    const cues = {};
    const step = Math.floor(count / runs.length) % 2 === 0 ? 1 : -1;
    for (let i = 0; i < runs.length; i++) {
      const [name, run] = runs[(step * i + count + runs.length) % runs.length];
      const start = performance.now();
      const result = await run();
      const elapsed = performance.now() - start;
      if (!result || result.noAudio || !Number.isFinite(result.inference_ms)) throw new Error('Missing score');
      cues[name] = result.cue;
      if (stats.raw && ['raw', 'full_playback', 'timed', 'prior_timed'].includes(name) &&
          (!result.cue.language || ![...scores, 'echo'].every(k => Number.isFinite(result.cue[k])))) {
        throw new Error('Expected all 11 Full outputs');
      }
      if (count >= 3) stats[name].push([elapsed, result.inference_ms]);
    }
    if (stats.raw) {
      for (const key of [...scores, 'language', 'action', 'reply_after_ms']) {
        if (cues.raw[key] !== cues.full[key]) throw new Error('Absent playback drift in ' + key);
      }
    }
    if (stats.timed) {
      for (const k of [...scores, 'language', 'action', 'reply_after_ms']) {
        if (cues.full[k] !== cues.prior[k]) throw new Error('Ordinary pause changed ' + k);
      }
      for (const k of [...scores, 'language', 'echo']) {
        if (!['barge_in', 'backchannel'].includes(k) && cues.timed[k] !== cues.prior_timed[k]) {
          throw new Error('Protected playback result changed ' + k);
        }
      }
    }
    count++;
  }
  function quantile(pairs, col, fraction) {
    return Number(pairs.map(r => r[col]).sort((a, b) => a - b)[Math.ceil(pairs.length * fraction) - 1].toFixed(3));
  }
  const results = Object.fromEntries(Object.entries(stats).map(([name, times]) => [name, {
    p50_ms: quantile(times, 0, .5), p95_ms: quantile(times, 0, .95), worker_p50_ms: quantile(times, 1, .5),
  }]));
  const paired = Object.fromEntries(Object.entries(stats).filter(([k]) => k !== 'smart').map(([name, times]) => {
    const differences = times.map(([ms], i) => [ms - stats.smart[i][0]]);
    return [name, { faster_than_smart: differences.filter(([d]) => d < 0).length,
      median_delta_ms: quantile(differences, 0, .5) }];
  }));
  console.log(JSON.stringify({ cpu: cpus()[0].model, threads, n: count - 3, node: process.version, hashes,
    inputs: inputDigest.digest('hex'), results, paired, one_minute_load: [startLoad, loadavg()[0]] }, null, 2));
} finally {
  call.close(); priorCall?.close();
  await Promise.all([voice.close(), reference?.close(), prior?.close()]);
}
