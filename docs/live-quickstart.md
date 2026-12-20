# Run Cuewise Full v0.9.7 locally

This evaluation uses **one ONNX model**. Node sends audio to a local persistent Python worker. The language list, action thresholds and streaming decisions are available from JavaScript. Keep automatic playback cancellation disabled until you have measured errors on your own calls. See the [results](full-v097.md) and [notices](../NOTICE).

## First run

Use Python 3.11 or later and Node.js. The example was tested using Node 24. In the existing development checkout run `node js/try-full.mjs --demo`. In the extracted evaluation package, run these commands from its root.

```bash
shasum -a 256 -c SHA256SUMS
python3 -m venv .venv
.venv/bin/python -m pip install -e .
PYTHON=.venv/bin/python node --test js/live.test.mjs
LANGUAGES=en-IN,hi,ta node js/try-full.mjs --demo
```

The demo checks all 11 fields on a generated tone. Ignore its language and intent scores. To hear the model's decisions on speech, pipe an utterance trimmed to the last word. The example appends 200 ms of silence, reads the last eight seconds and prints JSON. The example never uploads audio.

```bash
ffmpeg -v error -i caller.wav -ac 1 -ar 16000 -f s16le - | LANGUAGES=en,hi,ta node js/try-full.mjs
```

To consider all 48 labels, omit `LANGUAGES`. Supply a shortlist only when you know which languages may be present. A one-language list always picks that language. Look at `unrestricted_language`, `outside_language_list`, `language_list_mass` and `language_probability` before routing. The within-list probability alone can be high even with very little evidence.

## Integrate a call

Use a single engine for the process, then one independent call and one stream per conversation. The extracted package places the model in its root. From the repository, set `FULL_MODEL=runs/full-v097/candidate/cuewise-full.onnx` and `PYTHON=.venv-train/bin/python`.

```js
import { loadFull } from './js/voice.mjs';

const engine = await loadFull({
  python: process.env.PYTHON || '.venv/bin/python',
  model: process.env.FULL_MODEL || './cuewise-full.onnx',
  languages: ['en-IN', 'hi', 'ta'],
  turnProfile: 'general',
  threads: 4,
});
const call = engine.call();
const stream = engine.live();

// Await packets in order. Supply the actual loudspeaker samples during playback.
async function onPacket(mic, agentAudio, agentSpeaking) {
  const events = await stream.push(mic, { agentSpeaking, agentAudio });
  for (const e of events) {
    if (e.event === 'speech_start') call.resume();
    if (e.cue) console.log(e.at_ms, e.action, e.cue.barge_in, e.cue.echo);
  }
  return events;
}

// The host maintains the caller's rolling audio window and its silence timer.
async function onPause(lastEightSeconds, silenceMs) {
  const r = await call.predict(lastEightSeconds, { silenceMs });
  if (r && !r.noAudio) return r.cue;
}

async function endCall() {
  call.close();
  await stream.close();
}
// Await engine.close() once, after the last call has ended.
```

- Use mono signed 16 kHz little-endian PCM16, typically 512 samples or 1,024 bytes per packet. Keep playback and microphone channels aligned. Pass `agentSpeaking: false` when playback ends to rearm the next decision.
- The VAD emits starts and ends. During playback it schedules reads at 500 and 800 ms after its estimated start. A stop is a suggestion for the host. Recover gracefully from missing reference audio instead of inventing a silent track.
- On a pause ask at 200, 500, 800 and 1,200 ms if the caller is still silent. Replace the pending deadline using `reply_after_ms` measured from the end of speech. Cancel it when speech resumes. The current SDK defaults to `max_hold_ms=0`. The continuation score cannot block a reply. Remove an older positive override to pick up this behavior. The separate hard timeout is 1,500 ms by default on repeated reads. The [measured trade-off](delay-plan.md) includes more early replies. The Full file sets the barge-in threshold to 0.5 in both clients.
- Use `turnProfile: 'indic'` only where you have evaluated that choice. This changes the endpoint score. Language selection is independent. Override the language list on a call or a prediction. Set `languages: null` on the Node request to remove an inherited restriction.
- The host supplies timestamped words for provider suggestions and timed masking, and a language model for drafting. Keep unreviewed audio private. No external service or second inference model is needed for Cuewise itself.

## Python

```python
from cuewise import Cuewise

engine = Cuewise.load("cuewise-full.onnx", threads=4,
                      languages=["en-IN", "hi", "ta"], turn_profile="general")
stream = engine.live()

def on_playback(mic, rendered):
    return stream.push(mic, rendered, agent_speaking=True)

def on_pause(window, silence_ms):
    return engine.predict(window, silence_ms=silence_ms).as_dict()
```

Use `stream.reset()` at call teardown. Start a new stream for the next caller. Keep speech, transcripts and unredacted audio out of logs.
