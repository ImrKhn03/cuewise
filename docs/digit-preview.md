# Speech-to-speech digit masking experiment

19 December 2026 · [Full parent model](full-v098-paired.md) · [Release plan](v1-release-plan.md)

See the [second experiment](digit-context.md) for a matched comparison on fresh phrases, shorter buffering and explicit private turns. The results below describe the original 240 ms filter.

**Synthetic tests only. Do not use this filter to protect real callers.** It exposed some samples in 11 of 22 spoken digit sequences. The live console and default model remain unchanged. No provider received the synthetic test audio.

## What a host supplies

Send mono 16 kHz signed little-endian PCM16 to the local stream. No transcript, word timestamps or external recognition service is required. The graph takes the original log-mel input and a synchronized PCM block. The [Python client](../python/cuewise/privacy/__init__.py) handles alignment. The [JavaScript client](../js/digit-preview.mjs) keeps a local Python worker open per call.

The client waits for a 240 ms block plus 240 ms of following audio. It returns filtered 240 ms blocks in order. With 32 ms packets, the first possible output arrives after 480 ms of input plus processing. An empty buffer means wait. The local turn detector should continue using the original packets. Only evaluate filtered output in a local test sink.

```js
import { openDigitPreview } from './js/digit-preview.mjs';

async function testSyntheticStream(packets, localSink) {
  const filter = await openDigitPreview({
    model: 'runs/full-v098/digit-experiment/filtered/cuewise-full.onnx',
    python: '.venv-train/bin/python',
  });
  try {
    for await (const pcm of packets) {
      const filtered = await filter.push(pcm);
      if (filtered.length) await localSink(filtered);
    }
    await localSink(await filter.finish());
  } finally {
    filter.close();
  }
}
```

An explicit `forceMute: true` on a packet silences its samples even when the model misses them. Python accepts `DigitPreview(engine).push(pcm, force_mute=True)` on a persistent stream created once per caller. The choice stays with the input packet while it is buffered. Use `finish()` for a silent tail of the same duration or `close()` to discard pending audio. Never retry a failed request with original speech. A missed prediction can still pass unmarked samples. The model does not buffer a whole sensitive phrase to verify it.

## What changed in the weights

The [projection](../training/model/digit_build.py) is a regularized linear solve on four existing encoder layers using local synthetic development speech. The 1,536 coefficients and bias are stored in the single Full ONNX file. The original 11 outputs remain available alongside 30 frame scores in `spoken_digit_score` and a filtered block in `masked_pcm`. Scores are uncalibrated. The [ONNX masking operations](../training/model/digit_mask.py) compare the maximum 80 ms moving average with 0.62. A triggered block becomes silence. There is no bleep tone, entity classification, email, address, name or general PII recognition in this experiment.

## What the tests showed

The [fixtures](../eval/digit_audio.py) comprise 208 local macOS synthesized clips. Fitting used 120 clips and calibration used 44. The remaining 44 were two number strings and two ordinary phrases per language, concatenated into eleven test streams. The languages were English, Hindi, Bengali, Kannada, Tamil, Telugu, Spanish, French, German, Italian and Portuguese. Five Indian-language tests reuse the fitting voices. Phrase cuts and synthetic speech cannot establish performance on real callers.

| Outgoing audio check | Result |
|---|---:|
| Digit sequences with every nonzero sample muted | 11 / 22 |
| Nonzero samples inside digit spans that escaped | 33,114 / 638,029 (5.2%) |
| Nonzero ordinary speech samples muted | 133,417 / 423,657 (31.5%) |
| Explicitly muted test samples that escaped | 0 / 20,160 |
| Checks matching all 11 original outputs bit for bit | 32 / 32 |
| Processing per emitted block, median / p95 | 20.3 / 24.9 ms |

The [probe](../eval/digit_check.py) counts nonzero samples of trimmed spans, including added background noise. The sample fraction does not measure how many digits a listener could recover. The processing figures cover 305 emitting calls in Python with four CPU threads. They exclude buffering, provider latency and Node transport. The JavaScript and Python streams produced identical output on the 108,122-sample English fixture.

The local [filtered graph](../runs/full-v098/digit-experiment/filtered/cuewise-full.onnx) has SHA-256 `6e7ff6c8e771651278ef3caad640b5c59309901f215811c8661ec4f6b25f5e06`. The [probe record](../runs/full-v098/digit-experiment/filtered/probe.json) includes per-language results. The intermediate graph one directory up only scores frames.

For reproduction with a fresh local artifact directory, use `PYTHONPATH=training:python:eval` and run `eval/digit_audio.py`, `-m model.digit_frames`, `-m model.digit_build`, `-m model.digit_mask` and `eval/digit_check.py` with the training interpreter. The fixture generator needs the listed macOS voices. Synthetic audio stays in the ignored local runs directory. Keep these test assets local.

Next, use new connected-speech examples with varied accents, natural pauses and ordinary numbers. Evaluate whole-sequence leakage, ordinary speech loss and time to first filtered sample together. Measure known sensitive prompts separately from unexpected disclosures. Keep the current probes out of the next fit.
