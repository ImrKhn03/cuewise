// Local experimental spoken-digit masking for synthetic tests. One worker per call.
// Await each push. Never send raw speech on timeout, close or error.
import { spawn } from 'node:child_process';
import { delimiter } from 'node:path';
import { fileURLToPath } from 'node:url';

export async function openDigitPreview({ model, python = process.env.PYTHON || 'python3', timeoutMs = 10000, threads = 4 } = {}) {
  if (typeof model !== 'string' || !model || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 60000) {
    throw new TypeError('Expected a model path and timeout in milliseconds');
  }
  if (!Number.isSafeInteger(threads) || threads < 1 || threads > 64) {
    throw new RangeError('Expected 1 to 64 CPU threads');
  }
  const env = { ...process.env, PYTHONPATH: [fileURLToPath(new URL('../python/', import.meta.url)),
    process.env.PYTHONPATH].filter(Boolean).join(delimiter) };
  const child = spawn(python, ['-m', 'cuewise.privacy', model, String(threads)], { env, stdio: ['pipe', 'pipe', 'ignore'] });
  let waiting, closed = false, input = Buffer.alloc(0), queued = 0, privateMode = false;
  function close() {
    if (closed) return;
    closed = true;
    if (waiting) {
      clearTimeout(waiting.timer);
      waiting.reject(new Error('Digit preview stopped. Discard pending audio.'));
      waiting = undefined;
    }
    input.fill(0);
    child.stdin.destroy();
    child.kill();
  }
  function wait(expected) {
    return new Promise((resolve,reject) => {
      waiting = { resolve, reject, expected, timer: setTimeout(close, timeoutMs) };
    });
  }
  const ready = wait(-1);
  for (const source of [child,child.stdout,child.stdin]) source.on('error',close);
  child.once('close',close);
  child.stdout.on('data',chunk => {
    if (closed || !waiting) return close();
    input = Buffer.concat([input,chunk]);
    if (input.length < 4) return;
    const startup = waiting.expected === -1;
    if (startup ? input.toString('ascii',0,4) !== 'RDY2' : input.readUInt32LE(0) !== waiting.expected) {
      return close();
    }
    const n = startup ? 4 : waiting.expected;
    if (input.length < 4+n) return;
    if (input.length !== 4+n) return close();
    const job = waiting;
    waiting = undefined;
    clearTimeout(job.timer);
    const result = Buffer.from(input.subarray(4));
    input.fill(0);
    input = Buffer.alloc(0);
    job.resolve(result);
  });
  const blockBytes = (await ready).readUInt32LE(0);
  if (![5120,7680].includes(blockBytes)) {
    close();
    throw new Error('Unsupported digit filter block size');
  }
  async function send(op,pcm) {
    if (closed || waiting) throw new Error('Stream closed or busy');
    const header = Buffer.alloc(5);
    header[0] = op;
    header.writeUInt32LE(pcm.length,1);
    queued += pcm.length;
    const expected = op >= 3 ? 0 : op === 2 ? queued : Math.max(0,Math.floor(queued/blockBytes)-1)*blockBytes;
    queued -= expected;
    const response = wait(expected);
    child.stdin.write(Buffer.concat([header,pcm]));
    return response;
  }
  return {
    blockSamples: blockBytes / 2,
    async setPrivate(enabled) {
      if (typeof enabled !== 'boolean' || waiting) {
        close();
        throw new Error('Expected a boolean and an idle stream');
      }
      await send(enabled ? 3 : 4, Buffer.alloc(0));
      privateMode = enabled;
    },
    async push(pcm,{ forceMute = false } = {}) {
      if (!Buffer.isBuffer(pcm) || !pcm.length || pcm.length%2 || pcm.length>256000 || typeof forceMute !== 'boolean') {
        close();
        throw new TypeError('Expected mono 16 kHz PCM16 and a boolean forceMute');
      }
      const muted = forceMute || privateMode;
      return send(Number(muted),muted ? Buffer.alloc(pcm.length) : pcm);
    },
    async finish() {
      try { return await send(2,Buffer.alloc(0)); }
      finally { close(); }
    },
    close,
  };
}
