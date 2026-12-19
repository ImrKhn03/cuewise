// Keep a local Python/ONNX worker warm. All audio is PCM16 LE, mono, 16 kHz.
import { spawn } from 'node:child_process';
import { delimiter } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createInterface } from 'node:readline';

function pcmLength(buffer) {
  if (!Buffer.isBuffer(buffer) || !buffer.length || buffer.length % 2 || buffer.length > 256000) {
    throw new TypeError('Expected a PCM16 Buffer containing up to eight seconds');
  }
  return buffer.length;
}

export function languageList(info, input) {
  if (input == null) return undefined;
  if (!Array.isArray(input) || !input.length) throw new TypeError('Expected a nonempty languages array');
  const selected = new Set();
  const aliases = info.language_aliases ?? {};
  for (const item of input) {
    const tag = typeof item === 'string' ? item.trim().toLowerCase().replaceAll('_', '-') : '';
    const code = tag.split('-')[0];
    if (!/^[a-z]+(?:-[a-z0-9]{1,8})*$/.test(tag) || (tag.includes('-') && code.length > 3)
        || !Object.hasOwn(aliases, code)) throw new RangeError('Unsupported language ' + tag);
    selected.add(aliases[code]);
  }
  return info.languages.filter(code => selected.has(code));
}

export function validateTurnProfile(info, profile) {
  if (typeof profile !== 'string' || !info.turn_profiles?.includes(profile)) {
    throw new RangeError('Unsupported turn profile for this model');
  }
  return profile;
}

export async function loadCuewise({ model, pauseModel, policy = {}, pausePolicy = {}, threads = 1, parallel = 1,
                                    python = 'python3', maxPending = 8, languages, turnProfile = 'general' } = {}) {
  if (!model || typeof model !== 'string') throw new TypeError('Specify a local model path');
  if (!Number.isInteger(maxPending) || maxPending < 1) throw new RangeError('Invalid maxPending');
  if (!Number.isInteger(threads) || threads < 1) throw new RangeError('Invalid thread count');
  if (!Number.isInteger(parallel) || parallel < 1 || parallel > 8) throw new RangeError('Invalid parallel count');
  const env = {
    ...process.env,
    PYTHONPATH: [fileURLToPath(new URL('../python/', import.meta.url)), process.env.PYTHONPATH]
      .filter(Boolean).join(delimiter),
    CUEWISE_POLICY: typeof policy === 'string' ? policy : JSON.stringify(policy),
    CUEWISE_THREADS: String(threads),
    CUEWISE_PARALLEL: String(parallel),
    CUEWISE_PAUSE_MODEL: pauseModel || '',
    CUEWISE_PAUSE_POLICY: typeof pausePolicy === 'string' ? pausePolicy : JSON.stringify(pausePolicy),
  };
  const child = spawn(python, ['-m', 'cuewise.worker', model, '--pcm-frames'], { env, stdio: ['pipe', 'pipe', 'inherit'] });
  const pending = [];
  let closed = false;
  const ready = new Promise((resolve, reject) => pending.push({ resolve, reject }));
  const exited = new Promise(resolve => child.once('close', resolve));
  function fail(error) {
    closed = true;
    for (const job of pending.splice(0)) job.reject(error);
    if (child.exitCode == null && !child.killed) child.kill();
  }
  child.once('error', fail);
  child.stdin.once('error', fail);
  child.once('close', code => fail(new Error('Cuewise worker exited with code ' + code)));
  createInterface({ input: child.stdout }).on('line', line => {
    let response;
    try { response = JSON.parse(line); }
    catch (err) { return fail(err); }
    const job = pending.shift();
    if (!job) return fail(new Error('Unexpected worker response'));
    if (response.error) job.reject(new Error('Invalid prediction request'));
    else job.resolve(response);
  });
  const info = await ready;
  if (!info.ready) {
    fail(new Error('Worker did not initialize'));
    throw new Error('Worker did not initialize');
  }
  let defaults;
  try {
    defaults = languageList(info, languages);
    validateTurnProfile(info, turnProfile);
  }
  catch (error) { fail(error); throw error; }
  let streamId = 0;
  function send(request, audio, agentAudio) {
    if (closed) throw new Error('Cuewise worker is closed');
    if (pending.length >= maxPending && request.stream_op !== 'close') throw new Error('Cuewise worker is busy');
    const header = Buffer.from(JSON.stringify(request) + '\n');
    if (header.length > 4096) throw new RangeError('Request header is too long');
    // Copy both channels before the host can reuse either buffer.
    const frame = Buffer.concat(agentAudio == null ? [header, audio] : [header, audio, agentAudio]);
    return new Promise((resolve, reject) => {
      pending.push({ resolve, reject });
      child.stdin.write(frame);
    });
  }
  return {
    info,
    async predict(audio, { silenceMs = 0, quickPause = false, agentSpeaking = false, agentAudio, vadOnly = false,
                           rawEchoWhenSilent = true, overlapMs, roomGuard = false, languages,
                           turnProfile: profile = turnProfile } = {}) {
      if (closed) throw new Error('Cuewise worker is closed');
      if (pending.length >= maxPending) throw new Error('Cuewise worker is busy');
      if (overlapMs != null && (!Number.isSafeInteger(overlapMs) || overlapMs < 0)) throw new RangeError('Invalid overlapMs');
      if (!Number.isFinite(silenceMs) || silenceMs < 0) throw new RangeError('Invalid silenceMs');
      if (typeof agentSpeaking !== 'boolean') throw new TypeError('Invalid speaker state');
      if (quickPause && !pauseModel && !agentSpeaking) throw new Error('Missing pauseModel');
      const request = { mic_bytes: pcmLength(audio), silence_ms: silenceMs, quick_pause: quickPause, vad_only: vadOnly,
                        room_guard: roomGuard === true,
                        languages: languages === undefined ? defaults : languageList(info, languages),
                        turn_profile: validateTurnProfile(info, profile),
                        raw_echo_when_silent: rawEchoWhenSilent, agent_speaking: agentSpeaking, overlap_ms: overlapMs,
                        agent_bytes: agentAudio == null ? 0 : pcmLength(agentAudio) };
      return send(request, audio, agentAudio);
    },
    live({ languages, reads = [500, 800], detector = 'adaptive', turnProfile: profile = turnProfile } = {}) {
      if (closed) throw new Error('Cuewise worker is closed');
      if (!['adaptive', 'legacy', 'room'].includes(detector)) throw new RangeError('Unknown detector');
      if (!info.skills.includes('voice_activity') || !info.hears_agent || !info.heads.includes('barge_in')
          || (detector === 'adaptive' && !info.live_playback)) throw new Error('Model lacks live playback support');
      if (!Array.isArray(reads) || !['[500]','[800]','[500,800]'].includes(JSON.stringify(reads))) {
        throw new RangeError('Expected [500], [800] or [500, 800]');
      }
      const selection = languages === undefined ? defaults : languageList(info, languages);
      const selectedProfile = validateTurnProfile(info, profile);
      const schedule = [...reads];
      const id = ++streamId;
      let seq = 0, busy, ended = false, closing;
      async function packet(op, audio, agentAudio, agentSpeaking) {
        if (ended || closed) throw new Error('Stream closed');
        if (busy) throw new Error('Await the previous packet');
        if (op === 'prime' && seq) throw new Error('Prime only an empty stream');
        const n = pcmLength(audio);
        if (op === 'push' && n > 2048) throw new RangeError('Send up to 1024 samples per packet');
        if (typeof agentSpeaking !== 'boolean') throw new TypeError('Invalid speaker state');
        if ((agentSpeaking && agentAudio == null) || (agentAudio != null && pcmLength(agentAudio) !== n)) {
          throw new TypeError('Supply a matching playback packet');
        }
        const req = { stream_id: id, stream_op: op, sequence: seq, mic_bytes: n,
          agent_bytes: agentAudio?.length ?? 0, agent_speaking: agentSpeaking };
        if (!seq) Object.assign(req, { languages: selection, reads: schedule, detector, turn_profile: selectedProfile });
        busy = send(req, audio, agentAudio);
        try {
          const result = await busy;
          seq++;
          return result;
        } finally { busy = undefined; }
      }
      return {
        prime(pcm, agentAudio) { return packet('prime', pcm, agentAudio, false); },
        async push(pcm, { agentAudio, agentSpeaking = false } = {}) {
          return (await packet('push', pcm, agentAudio, agentSpeaking)).events;
        },
        close() {
          ended = true;
          return closing ??= (async () => {
            if (busy) await busy.catch(() => {});
            if (!closed && seq) {
              await send({ stream_op:'close', stream_id:id, mic_bytes:0, agent_bytes:0 }, Buffer.alloc(0));
            }
          })();
        },
      };
    },
    close() {
      if (!closed) child.stdin.end();
      closed = true;
      return exited;
    },
  };
}
