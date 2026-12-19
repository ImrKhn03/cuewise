// Pipe an utterance ending at the last spoken sample. Add a known pause locally.
import { loadFull } from './voice.mjs';

const silenceMs = Number(process.argv[2] ?? 200);
if (!Number.isInteger(silenceMs) || silenceMs < 0 || silenceMs > 1500) {
  throw new RangeError('Expected a pause of 0 to 1500 milliseconds');
}
if (process.stdin.isTTY) throw new Error('Pipe signed little-endian PCM16, 16 kHz mono to stdin');
const limit = 256000 - silenceMs * 32;
let pcm = Buffer.alloc(0);
for await (const chunk of process.stdin) pcm = Buffer.concat([pcm, chunk]).subarray(-limit);
if (!pcm.length || pcm.length % 2) throw new Error('Missing or incomplete PCM16 input');
const voice = await loadFull({ python: process.env.PYTHON || '.venv-train/bin/python' });
const call = voice.call();
try {
  const result = await call.predict(Buffer.concat([pcm, Buffer.alloc(silenceMs * 32)]), { silenceMs });
  console.log(JSON.stringify(result, null, 2));
} finally {
  call.close();
  await voice.close();
}
