# Local spoken-digit masking, second experiment

19 December 2026 · [First experiment](digit-preview.md) · [Release plan](v1-release-plan.md)

**For local research only.** Never rely on automatic masking to protect a caller. Both versions can pass spoken digits and suppress ordinary speech. A number detector cannot tell a one-time password from a price. These builds do not identify names, addresses, payment details by type or other personal information. The [human speech check](room-filter.md#privacy) found leaks in 18 of 24 digit runs. The microphone console sends speech to transcription without automatic digit masking, including when noise suppression is on.

## Using a known private part of a call

A host that knows when it is collecting a sensitive answer can prevent that part from reaching the filtered output. Turn on private mode **before** prompting, and keep it on through the caller's entire response and corrections. No word timestamps are needed. The switch clears queued samples, replaces input with silence and bypasses inference on fully protected blocks. Turning it off does not uncover pending private samples. The switch cannot recall audio that has already left the stream. It cannot protect a separate recording, raw microphone upload, transcript or log.

Use a single ordered stream per call. Await each JavaScript operation. In a synthetic test, send only nonempty output to the local test sink. Never substitute the original input after a timeout, an empty result or a failed request. Keep turn detection on the original local audio path. A speech-to-speech service cannot understand a response that has been silenced.

```js
import { openDigitPreview } from './js/digit-preview.mjs';

const stream = await openDigitPreview({
  model: 'runs/full-v098/digit-context/cuewise-full.onnx',
  python: '.venv-train/bin/python',
});
try {
  for await (const event of syntheticCall) {
    if (event.kind === 'private-start') await stream.setPrivate(true);
    else if (event.kind === 'private-end') await stream.setPrivate(false);
    else if (event.kind === 'pcm') {
      const audio = await stream.push(event.pcm);
      if (audio.length) await localSink(audio);
    }
  }
  await localSink(await stream.finish());
} finally {
  stream.close();
}
```

In Python, create `stream = DigitPreview(engine)` with `from cuewise.privacy import DigitPreview`. Use `stream.set_private(True)` and `stream.set_private(False)` at the same boundaries. Both clients also support a one-packet override using `forceMute` in Node or `force_mute` in Python. In both versions `finish()` returns silence for an incomplete tail and `close()` discards pending audio.

## What changed

The [second graph](../runs/full-v098/digit-context/cuewise-full.onnx) is one eight-second Full model with the same 11 original outputs, 48 languages, a block score and gated PCM. It consumes mono signed little-endian PCM16 at 16 kHz through the client. The client synchronizes the PCM block and the acoustic features. A low-level caller must use the matching time interval for both inputs.

The [closed-form solve](../training/model/digit_temporal.py) uses two internal encoder layers. It combines averages of adjacent speech with the mean absolute deviation around the outgoing block. The [exporter](../training/model/digit_export.py) adds 3,840 projection weights and one bias to the frozen Full parent, then applies the mute inside ONNX. The score is uncalibrated. The clients select the block length from model metadata. The second graph decides every 160 ms after 160 ms of lookahead. The first graph decides every 240 ms after 240 ms of lookahead.

The [fixture generator](../eval/digit_more.py) created 220 additional local synthetic clips. Of these, 132 joined 120 original fitting clips. Model selection used only the earlier 44 calibration clips. The old probe was excluded. The final comparison uses the remaining 88 fresh clips across English, Hindi, Bengali, Kannada, Tamil, Telugu, Spanish, French, German, Italian and Portuguese. These are synthetic phrases joined with short gaps. Some voices recur across partitions. No real callers, connected spontaneous speech or production networks were tested.

The [comparison](../eval/digit_compare.py) feeds both versions the same mixed streams and then separately reuses the ordinary phrases without numbers. A run passes only when every nonzero sample in its annotated interval is muted. The sample measures cover nonzero samples within trimmed intervals, including background noise. They cannot establish how much a listener could understand. Silence added at the end lets every scored sample reach a real decision. Explicit private mode is off during the automatic comparison.

## Matched comparison

| Measure on the same fresh clips | First filter | Second filter |
|---|---:|---:|
| Completely silenced sequences | 25/44 | 26/44 |
| Digit samples that passed through | 5.24% | 5.06% |
| Ordinary speech muted in mixed streams | 57.68% | 49.28% |
| Ordinary speech muted in speech-only controls | 55.51% | 44.66% |
| Input needed before first decision | 480 ms | 320 ms |
| Sustained replay processing median / p95 | 127.4 / 210.9 ms | 127.3 / 217.5 ms |

The second graph leaked 56,554 of 1,118,052 nonzero digit samples. It muted 444,396 of 901,744 ordinary speech samples in the mixed streams. These results are too weak to justify automatic redaction. Even when the whole-sequence count improves, sample leakage can rise. In Hindi, 2/4 sequences were entirely muted versus 1/4 before, but exposure rose from 3.1% to 9.5%. French exposure rose from 5.2% to 27.3%. Spanish and Italian also lost coverage. English stayed at 4/4, with ordinary speech loss falling from 57.3% to 18.3%. Each language had only four sequences. See [all language counts](../runs/full-v098/digit-context/comparison.json).

## Timing on this machine

The sustained comparison above sent packets as quickly as the model accepted them. Its p95 exceeded 160 ms, so the shorter interval can add backlog under load. A separate [paced replay](../eval/digit_pace.py) sent one warm stream in 32 ms packets at normal speed for 12 seconds per setting. It measures local delivery with Python. No provider or network time is included.

| CPU threads | First output | Processing median / p95 | Packet queue p95 | End of block to filtered output p95 |
|---:|---:|---:|---:|---:|
| 4 | 358 ms | 31.1 / 33.5 ms | 5.0 ms | 198.5 ms |
| 2 | 382 ms | 41.3 / 42.7 ms | 15.1 ms | 207.7 ms |
| 1 | 425 ms | 69.1 / 77.3 ms | 42.4 ms | 242.3 ms |

All 74 emitting reads in each paced run finished within 160 ms. The client waits for 160 ms of future audio after the block ends. The first sample in each block therefore waits another 160 ms relative to its last sample. The large timing difference between the two workloads needs a longer concurrent test. Four threads remain the preview default in Node and can be overridden via `threads`. See [timing measurements](../runs/full-v098/digit-context/paced.json).

The next weight experiment should use diverse, continuous human speech from authorized development sources, including non-sensitive numbers and phrases that sound like digits. Check the start and end of each sensitive sequence separately. Keep this comparison set out of future fitting.

## Reproduction

The work uses the existing local Full parent, first synthetic fixtures and macOS voices. In a new artifact directory, with `PYTHONPATH=training:python:eval`, run the following commands in order. Study artifacts live under `runs/full-v098/digit-context/` and are kept locally. The calibration and evaluation writers refuse to replace existing records.

```sh
.venv-train/bin/python eval/digit_more.py
.venv-train/bin/python -m model.digit_context base calibrate extra
.venv-train/bin/python -m model.digit_temporal
.venv-train/bin/python -m model.digit_export
.venv-train/bin/python eval/digit_compare.py
.venv-train/bin/python eval/digit_pace.py
```

The exported graph SHA-256 is `48807deaa6ce67abe40e0c3c3cd358ede4d0819a90b1ff0531ef886a44d142ed`. On 57 calibration checks the maximum score error against NumPy was under 0.000001. All original outputs were bit-identical across 32 comparison windows.
