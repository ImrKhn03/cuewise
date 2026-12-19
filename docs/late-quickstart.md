# Cuewise Full v0.9.6 · Local evaluation

**Keep automatic playback cancellation disabled.** This package contains one Full ONNX graph and the matching Python and JavaScript clients. The 800 ms transfer improves the paired replay counts. It still missed 57 of 121 interruptions with simulated synthetic playback. See the [study](full-v096.md) and [NOTICE](../NOTICE).

### Install and verify

Use Python 3.11 or newer and Node.js 24. Run from the extracted folder.

```bash
shasum -a 256 -c MODEL.sha256
python3 -m venv .venv-train
.venv-train/bin/python -m pip install -e .
node --test --test-concurrency=1 js/*.test.mjs
```

All nine tests should pass. ONNX Runtime may warn that optional inputs are overridable. This preserves the original two-input interface. Use the included runtime to prepare the extra filtered waveform at 800 ms.

### Compare the two reads

To replay an annotated episode locally, use two synchronized mono PCM16 little-endian files at 16 kHz with equal lengths and no file headers. The third argument is the caller onset in samples from the start of both files. For example, 120000 samples places the onset at 7.5 seconds. Both files must continue at least 800 ms beyond the onset.

```bash
node js/check-overlap.mjs mic.pcm playback.pcm 120000
```

The tool reports both predictions even if the first one would have interrupted. In a streaming host, skip the second read if the agent has already yielded. A missing or approximate timestamp should be left unspecified. The streaming VAD can fire late or while the agent's voice echoes. Its signal alone cannot confirm the onset of a new caller.

### JavaScript

Use the latest eight seconds of synchronous caller and playback samples, ending at the actual read time. For the second check, advance both buffers by 300 ms. The example assumes an ongoing agent reply and a host with verified onset timing.

```js
import { loadFull } from './js/voice.mjs';

const voice = await loadFull({
  model: 'runs/full-v096/candidate/cuewise-full.onnx',
  python: '.venv-train/bin/python',
  threads: 4
});
const call = voice.call();
try {
  const first = await call.predict(mic500, {
    agentSpeaking: true, agentAudio: playback500, overlapMs: 500
  });
  if (first && first.action !== 'interrupt' && stillPlaying) {
    const next = await call.predict(mic800, {
      agentSpeaking: true, agentAudio: playback800, overlapMs: 800
    });
    console.log(next?.action, next?.cue.barge_in, next?.cue.echo);
  }
} finally {
  call.close();
  await voice.close();
}
```

### Python

```python
from cuewise import Cuewise
cw = Cuewise.load("runs/full-v096/candidate/cuewise-full.onnx", threads=4)
first = cw.predict(mic500, agent_audio=playback500, agent_speaking=True, overlap_ms=500)
if first.action != "interrupt" and still_playing:
    second = cw.predict(mic800, agent_audio=playback800, agent_speaking=True, overlap_ms=800)
    print(second.action, second.barge_in, second.echo)
```

### Streaming VAD

Use `await call.vad(micPacket, playbackPacket)` in JavaScript. In Python, create `detector = cw.vad()` once per call and use `detector.push(mic_packet, playback_packet)` for every packet. Send aligned 32 ms packets containing 512 samples per channel. The optional experimental guard is available through `voice.call({roomGuard: true})` or `cw.vad(room_guard=True)`. It reduced the number of room windows containing activity and increased the number with new false starts in one simulation. It defaults to off. The full echo veto is unchanged.
