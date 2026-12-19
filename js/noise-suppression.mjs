// Local spectral filter. Keep each call's noise estimate independent.
// Feed original packets to the live detector and filtered packets to STT.
import { spawn } from 'node:child_process';
import { delimiter } from 'node:path';
import { fileURLToPath } from 'node:url';

export async function openNoiseSuppression({ model, python = process.env.PYTHON || 'python3', timeoutMs = 10000 } = {}) {
  if (typeof model !== 'string' || !model || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 60000)
    throw new TypeError('Expected a model and timeout in milliseconds');
  const env = { ...process.env, PYTHONPATH: [fileURLToPath(new URL('../python/', import.meta.url)),
    process.env.PYTHONPATH].filter(Boolean).join(delimiter) };
  const child = spawn(python, ['-m', 'cuewise.suppression', model], { env, stdio: ['pipe', 'pipe', 'ignore'] });
  const packets = child.stdout[Symbol.asyncIterator]();
  let busy = false, closed = false, sent = false;
  function close() {
    if (closed) return;
    closed = true;
    child.stdin.destroy();
    child.stdout.destroy();
    child.kill();
  }
  child.on('error', close);
  child.stdin.on('error', close);
  async function exchange(packet, bytes) {
    if (closed || busy) throw new Error('Filter closed or busy');
    busy = true;
    const timer = setTimeout(close, timeoutMs);
    try {
      if (packet) child.stdin.write(packet);
      const out = Buffer.alloc(bytes);
      for (let at = 0; at < bytes;) {
        const { done, value } = await packets.next();
        if (done || closed || at + value.length > bytes) throw new Error('Missing or invalid filter response');
        at += value.copy(out, at);
      }
      return out;
    } catch (error) {
      close();
      throw error;
    } finally {
      clearTimeout(timer);
      busy = false;
    }
  }
  if ((await exchange(null, 4)).toString() !== 'NS01') {
    close();
    throw new Error('Expected a Full graph with noise suppression');
  }
  return {
    delaySamples: 128,
    async push(pcm) {
      if (!Buffer.isBuffer(pcm) || pcm.length !== 1024) throw new TypeError('Expected 512 mono PCM16 samples');
      const out = await exchange(Buffer.concat([Buffer.from('P'), pcm]), 1024);
      sent = true;
      return out;
    },
    async finish() {
      if (busy || closed) throw new Error('Filter closed or busy');
      try { return await exchange(Buffer.from('F'), sent ? 256 : 0); }
      finally { close(); }
    },
    close,
  };
}
