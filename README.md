# Cuewise

A local audio model that tells a voice agent **when to speak, wait or yield**. Attach it to any
speech-to-text, language model and text-to-speech stack; it runs on the CPU next to your agent.

> Pre-release. The Python package defaults to Smart Turn v3.2. Load a local Cuewise ONNX file
> explicitly to evaluate a Full candidate. Weights and recorded audio are excluded from Git.

**17 December 2026** · [Full v0.9.7 results](docs/full-v097.md) · [Live quickstart](docs/live-quickstart.md) · [Roadmap](docs/roadmap.md)

The one-file evaluation build adds 48 language labels, optional language lists, an Indic turn profile
and automatic VAD starts for interruption decisions. Run `node js/try-full.mjs --demo` with the local
v0.9.7 file or set `FULL_MODEL` to its location. The Node client uses a local Python worker.
Keep automatic cancellation disabled. Some acknowledgment, echo and language checks failed.

The [v0.9.6 interruption study](docs/full-v096.md) compares two reads on 31 new calls. With simulated synthetic playback the new model caught 64 of 121 interruptions versus 46 for v0.9.4. See the [v0.9.6 evaluation instructions](docs/late-quickstart.md) and [development roadmap](docs/roadmap.md). The checkout still defaults to [v0.9.4](docs/full-v094.md). Use an explicit path to evaluate the new graph.
The [weight-space harness guide](docs/weight-space-harness.html) covers measurements, known limitations,
the exact recipe and reproducible validation commands.

## What it decides

At each pause in the caller's speech, Cuewise returns scores and an action:

| Head | Question | Action it drives |
|---|---|---|
| `voice_activity` | Is speech audible on the microphone? | Streaming speech start and end events |
| `end_of_turn` | Has the caller finished? | `end_turn` (reply now) or `wait` |
| `will_continue` | Will the caller resume within a second? | Informational for reply timing by default |
| `barge_in` / `backchannel` / `echo` | While the agent speaks: is this an interruption, an "uh-huh", or the agent's own voice? | `interrupt` or `ignore` |
| `language` / `phone_line` / `noise` / `speaking_rate` / `sentence_complete` | Facts about the call and the caller's last sentence | None; the host reads them |

Heads a model does not have are left out, and the host keeps its own behaviour for them.

## Quick start

```bash
pip install -e .
```

```python
from cuewise import Cuewise, Policy

cw = Cuewise.load("runs/full-v094/timed/cuewise-full.onnx",
                  policy=Policy(barge_in_threshold=0.5), threads=4)
session = cw.session(sample_rate=16000)    # 8 kHz telephone audio is resampled for you

session.push_audio(pcm_chunk)              # caller audio, PCM16 bytes or numpy
session.agent_speaking(False)
cue = session.at_pause(silence_ms=200)     # call when your VAD sees a pause; say how long the silence is so far
if cue.action == "end_turn":
    start_reply()
elif cue.reply_after_ms is not None:       # otherwise reply when the silence has lasted this long,
    reply_at_silence(cue.reply_after_ms)   # unless the caller speaks first (read again as the pause goes on)
```

Cancel the pending reply if the caller resumes. Otherwise replace it at each read, using 200, 500,
800 and 1,200 ms of silence for the default repeated-read evaluation. The deadline is measured from the
end of speech. Timed models default to a hard 1,500 ms deadline. Set `Policy(reply_timeout_ms=0)`
to let the host control the timeout. Pipecat uses its own timer with the one-read settings.

## One model for the voice stack

Use [Cuewise Full](docs/full-v094.md) for every turn, interruption and audio skill. Run one ONNX session per worker. In Python, feed synchronized playback audio with `session.push_agent_audio(agent_chunk)` and set `session.agent_speaking(True)` during playback. Supply real playback samples for echo decisions.

### Node.js

The [voice client](js/voice.mjs) uses built-in Node modules and one persistent Python worker. From this checkout choose the interpreter with Cuewise's Python dependencies installed. The local model path defaults to `runs/full-v094/timed/cuewise-full.onnx`. The weights stay on disk in that file and load once per worker.

```js
import { loadFull } from './js/voice.mjs';

const voice = await loadFull({ python: '.venv-train/bin/python', threads: 4 });
const call = voice.call();        // one per caller

async function onPause(pcm, silenceMs) {
  const result = await call.predict(pcm, { silenceMs });
  if (!result || result.noAudio) return; // stale prediction or digital silence
  const { action, cue } = result;
  return { action, deadlineMs: cue.reply_after_ms, scores: cue };
}

async function duringPlayback(pcm, agentAudio) {
  return call.predict(pcm, { agentSpeaking: true, agentAudio });
}

// When speech resumes, cancel any host reply timer and call call.resume().
// At hangup call call.close(). At application shutdown await voice.close().
```

Send a rolling Buffer containing up to eight seconds of mono 16 kHz PCM16, little endian. End caller and playback buffers at the same instant. A newer request or a call to `resume()` invalidates an in-flight answer for that caller. The worker defaults to serial inference and rejects new work when eight requests are outstanding. Each caller retains only their latest queued request. Call `resume()` when speech restarts to discard a pending prediction before inference. Use `parallel: 2` to try two simultaneous requests through one ONNX session, and measure latency on your machine before increasing it. Schedule only on voice activity or a pending pause. Deadlines count from the last speech sample. When the caller resumes, cancel speculative work as well as playback timers.

Both clients use the model’s recommended interruption threshold, 0.5 for the packaged Full graph. Older files with no recommendation use 0.7. A policy object overrides only the fields you supply. A TOML file supplies explicit overrides in the same way. The graph stores the turn timing. Use the Python policy field names below. Keep automatic language routing and unreviewed interruption control disabled during evaluation. Missing or silent playback disables the echo veto in both clients. The Node voice client omits the echo score in that case. Request `rawEchoWhenSilent: true` to return the raw diagnostic. Python defaults to returning that score. Pass `raw_echo_when_silent=False` to skip unused echo work when playback is absent.

### Optional interruption check at 500 ms

Full v0.9.4 has a second set of interruption weights for one specific decision time. Both clients use the original interruption weights unless the host provides a synchronized playback reference, the agent is speaking and the caller has been speaking for exactly 500 ms. Only supply this value if the audio window really ends 500 ms after caller onset. Keep the original behavior for unknown or approximate timings. Do not delay an earlier decision to reach this read. An activity event can arrive later than the actual start of speech.

```js
const check = await call.predict(pcm, { agentSpeaking: true, agentAudio, overlapMs: 500 });
```

```python
check = cw.predict(pcm, agent_speaking=True, agent_audio=agent_audio, overlap_ms=500)
```

This experimental setting is for logging alongside the current agent. The improvement was small and needs confirmation on new speakers. Continue to use the existing playback controller.

### Optional second interruption check

With `runs/full-v096/candidate/cuewise-full.onnx`, use the same 500 ms read. If the caller's onset is known, the agent is still playing and the first read did not interrupt, advance both synchronized buffers by 300 ms and supply `overlapMs: 800` or `overlap_ms=800`. Do not reuse the earlier buffers. For local comparisons use `node js/check-overlap.mjs mic.pcm playback.pcm onset_sample` on aligned 16 kHz mono PCM16 files. Use the [paired results](docs/full-v096.md) to interpret the extra delay and false stops.

### Streaming voice activity detection

Full v0.9.4 includes a VAD. The streaming client reads the six convolution layers from the same ONNX file at startup using the Python `onnx` package. The 11th graph output, `cue.voice_activity`, uses the full window's features. The streaming API uses the same weights with gain control on up to 1.28 seconds of history. Its scores can differ. These calls need no external speech detector.

Send consecutive 16 kHz mono PCM16 little-endian packets in order. A 32 ms packet contains 512 samples or 1,024 bytes. The API accepts up to 64 ms per packet. Keep a separate rolling eight-second microphone buffer for full predictions. Pass synchronized playback packets when available. Use zero-filled packets for silent stretches of that track.

```js
// Reuse the voice and call objects from above. Await each packet before sending the next one.
async function onAudioPacket(microphonePacket, playbackPacket) {
  const frame = await call.vad(microphonePacket, playbackPacket);
  if (!frame) return;  // call closed
  if (frame.event === 'speech_start') console.log('Speech detected', frame.at_ms);
  if (frame.event === 'speech_end') console.log('Pause detected', frame.silence_ms);
  return frame;
}
```

```python
detector = cw.vad()  # one per caller
frame = detector.push(microphone_packet, agent_audio=playback_packet)
print(frame["speaking"], frame["event"], frame["silence_ms"])
```

Both APIs start after at least 64 ms of scores at or above 0.5 and end after at least 96 ms below 0.35. Events use packet-end timestamps. The `microphone_probability` includes any speech in the microphone. A close delayed match with the supplied playback sets `playback_match` and suppresses `probability`. Reflections and distortion can still sound like speech. Keep the full interruption and echo checks during playback. A speech start alone cannot authorize stopping the agent.

After a speech end, continue counting silence from the last detected speech. At 200 ms or later, pass the rolling buffer and measured silence to the turn model. A speech end alone cannot authorize a reply. Use `call.resume()` and cancel the host timer on confirmed caller speech. The Node worker shares its queue with full inference, so a pending prediction can delay a packet. Pipecat and LiveKit retain their existing voice detectors unless you integrate these events explicitly.

### Transcript features in Node.js

```js
// Word times are absolute seconds on the caller's 16 kHz recording clock.
const hints = call.suggestedSettings(words, 'digits');
const draftAction = call.draft.update(transcript, cue, final);
call.recording.push(newPcmChunk);  // new samples only, separate from the prediction window
const reviewedPcm = call.recording.release(reviewedThroughSeconds, finalizedWords, {
  sensitive: privateWordIndices, bleep: blockedWords, paddingMs: 50,
});
```

Pass each finalized mask once and keep enough audio buffered for padding and transcript corrections. Late masks raise an error. Closing a call discards pending recording audio. `call.resume()` returns `cancel` when a draft should be discarded. The host owns text generation, playback, and provider configuration. Run `node --test js/voice.test.mjs` for the integration checks.

## Drafts and recording redaction

`DraftTracker.update(transcript, cue, final=False)` returns `start`, `keep`, `cancel`, `use` or
`wait`. Use one tracker per caller. Cancel on a revision or resumed speech and reset between turns.
A draft may prepare text only. Wait for both a final transcript and an end-of-turn decision before
using it. If no draft is ready at that point, generate the normal reply. The fallback uses repeated
transcript text, sentence completion and continuation.
An optional `model.skills --skill request_stable` head requires explicitly labelled positive and negative
examples. Full v0.9.4 uses the fallback. It has no trained stability head.

Keep recording redaction on its own buffered branch. Supply absolute word times in seconds and mark
sensitive word indices from the host. Digit and email tokens are masked automatically. The host must
identify other personal data, including spoken numbers, names and addresses. This helper cannot
guarantee detection of private speech. Review an interval completely before releasing it. Allow for
padding and future word timings at the boundary. Unreviewed samples should be discarded on shutdown.

```python
from cuewise import RedactionStream, Word, word_masks

recording = RedactionStream(sample_rate=16000)
recording.push(pcm_chunk)
masks = word_masks(finalized_words, sensitive=private_indices, bleep=blocked_words)
safe_chunk = recording.release(reviewed_through_seconds, masks)
```

## Recorded-call checks

The language head performed poorly on Hindi call recordings. Echo results so far use simulated echo.
Keep these outputs experimental. Run the following check against separately labelled recordings.
The example thresholds in `eval/recorded-gates.json` are proposed research criteria. Missing metrics
fail the check. A passing result on a small sample still requires wider validation.

```bash
PYTHONPATH=python .venv-train/bin/python eval/capabilities.py \
    runs/full-v094/timed/cuewise-full.onnx recorded-val.jsonl \
    --requirements eval/recorded-gates.json
```

Each line uses paths relative to `training/data`, synchronized 16 kHz mono tracks and absolute
seconds. Include only verified labels. Echo requires the agent track.

```json
{"session":"call-01","split":"val","synthetic":false,"audio_path":"mic.wav","agent_path":"agent.wav","audio_start":1,"audio_end":9,"labels":{"language":"hin","echo":false}}
```

## Plug into a framework

**Pipecat** (replaces Smart Turn in the user aggregator):

```python
from cuewise.integrations.pipecat import CuewiseTurnAnalyzer
turn_analyzer = CuewiseTurnAnalyzer(model="runs/full-v094/timed/cuewise-full.onnx")
```

Pipecat asks the model once at each pause, `VADParams.stop_secs` into the silence. If you changed that setting, pass
the same value as `CuewiseTurnAnalyzer(vad_stop_secs=...)` so the silence is counted from where the caller stopped.

**Pipecat with every Cuewise decision** (speech detection, pause reads, interruptions, the room filter and pace).
Put the processor right after the transport's input and give the user aggregator Pipecat's external turn strategies:

```python
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from cuewise import Cuewise
from cuewise.integrations.pipecat import CuewiseTranscriptFinalizer, CuewiseTurnProcessor

turns = CuewiseTurnProcessor(Cuewise.load("runs/full-v098/room-filter/cuewise-full.onnx"))
user = LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies())   # no vad_analyzer
Pipeline([transport.input(), turns, stt, CuewiseTranscriptFinalizer(), aggregators.user(), llm, tts,
          transport.output(), aggregators.assistant()])
```

`CuewiseTranscriptFinalizer` answers at Cuewise's reply with the words heard so far (the latest partial transcript),
instead of waiting for the speech-to-text service to finalize them; it needs a service that sends partial transcripts.

Only a real interruption stops the agent; an acknowledgement or the agent's own echo does not. Send
`CuewiseAudioFrame`s with the played audio as `reference` for the echo read. The mic console's Agent mode runs this
pipeline: see [its notes](examples/mic_console/README.md#how-an-agent-call-runs).

**LiveKit Agents** (a streaming turn detector):

```python
from cuewise.integrations.livekit import CuewiseTurnDetector
detector = CuewiseTurnDetector(model="runs/full-v094/timed/cuewise-full.onnx")
session = AgentSession(..., turn_handling={"turn_detection": detector})
```

## Settings

Pass a `Policy` or a TOML file to `Cuewise.load(policy=...)`:

```toml
[cuewise]
end_of_turn_threshold = 0.65  # higher = fewer cut-offs, slower replies; default: the model's own
silence_slope = 0.29          # how much each second of silence counts towards replying; default: the model's own
max_hold_ms = 0               # no continuation hold (default)
reply_timeout_ms = 1500       # repeated-read deadline, 0 lets the host time out
barge_in_threshold = 0.5      # floor-taking probability that interrupts the agent
```

The default Python and Node policy uses the finish score and elapsed silence for reply timing. The microphone console never holds a reply for the continuation score: it refuses hold settings. For an older SDK configuration with a positive `max_hold_ms`, remove that override or set it to zero. Existing Python engines and Node workers pick up new defaults when reloaded. The score remains available for diagnostics and optional draft preparation. Cancel pending output when speech resumes. Interruption detection can stop playback only after it starts.

For older benchmark comparisons only, set `max_hold_ms = 1500` and `hold_threshold = 0.5`. The new default shortened mean simulated wait from 614 to 522 ms and increased cut-ins from 397 to 490 on 1,658 unfinished pauses. See the [timing results](docs/delay-plan.md). The separate safety timeout may still fire on a low finish score.

Leave `end_of_turn_threshold` and `silence_slope` out to use the pair stored in the file.
Change both together. The original v0.8 repeated-read pair predates the corrected hold simulation.
Pipecat selects separate one-read settings with `Cuewise.load(one_read=True)`.
`eval/pipecat_run.py` replays recorded callers through Pipecat's own voice activity detector and turn
strategy to measure the second. `eval/eot_bench.py` scores a model by the rules of LiveKit's public end-of-turn
table (eot-bench); it is a re-implementation, so a number for publication should come from that benchmark's own tool.

`suggested_settings(words, next_answer=...)` returns provider hints: a speaking-rate multiplier kept within
0.85-1.15, a longer end-of-turn silence when the caller is about to read out digits or an address, and STT
keyword hints.

## Licence

Apache-2.0 for code and Cuewise weights. Third-party components and their licences are listed in `NOTICE`.
