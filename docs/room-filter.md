# Full v0.9.8 room filter preview

19 December 2026 · [Roadmap](roadmap.md) · [Release criteria](v1-release-plan.md)

[Full ONNX file](../runs/full-v098/room-filter/cuewise-full.onnx) · SHA-256 `9063a1ce268f0f0667098142113dd0fc12de459869e118f2fa6a122d87ded649`

Keep v0.9.7 as the local evaluation default. This preview uses the original eight-second context and 48 language labels. It adds a spectral gain output to the 11 standard outputs and the two experimental digit outputs. Automatic masking stays off. The independent release evaluation remains unused.

## What changes in the console

Agent mode no longer has this setting: its calls now run in Pipecat, where the model's own speech detector and overlap reads decide (see [How an Agent call runs](../examples/mic_console/README.md#how-an-agent-call-runs)). The rest of this section records the setting as it was measured. [Agent mode](../examples/mic_console/README.md) had a microphone setting called **Filter faint room sounds**. It compares the current microphone level with recent speech and background levels. A single 8 ms click cannot establish an active packet. While waiting for a reply, it silences very low packets outside a 160 ms speech tail. During playback, the detector keeps its original microphone and playback inputs. The host requires four active packets within the last 27 to stop the agent. A rejected 500 ms stop leaves the 800 ms opportunity open on the updated server. A loud competing voice can still trigger a stop. Very quiet voices can be missed.

A speech start alone previously canceled a pending batch reply. The host now waits for words before discarding that answer. Sustained foreground speech can request a final transcript without a partial. Missed or empty transcripts can use batch recognition. A timed-out final request without partial words resets its connection so a later answer cannot fill the wrong turn. The server retires stale connections and bounds individual batch network timeouts. Provider failures can still delay or prevent a reply.

Choose **Full v0.9.8 (room filter preview)** in the model selector to apply the spectral filter to both streamed and batch transcription. Browser noise suppression is a separate switch. An existing browser choice is respected. Observe mode has no transcription sink. Selecting the preview leaves voice activity and echo detection on their original clock. Sending spectrally filtered speech to the detector reduced timely stops from seven to six in the small playback check. We rejected that routing.

## Interruption weights

[Closed-form fitting](../training/model/wide_repair.py) changed 440 coefficients including biases across the 500 ms and 800 ms estimates. The two projections were selected together using first stops across speech restarts. Selection protected timely stops, false stops, mistiming, premature stops and the corresponding 500 ms counts on the development groups. The backchannel score shares the probability remaining after interruption. Its conditional fraction was preserved. No supplied-onset weights changed.

| Device replay | Paired build | Revised interruption weights |
|---|---:|---:|
| Timely / 120 interruptions | 61 | 61 |
| Timely at 500 ms | 31 | 32 |
| False stops / 310 acknowledgments | 20 | 19 |
| Mistimed stops | 9 | 9 |
| Median delay among timely stops | 791 ms | 683 ms |

The [stream replay](../eval/repair_validation.py) matched all 869 reads in 430 device scenarios to the cached decisions before adding suppression. Shifting one decision across the middle of this sample can move the median substantially. The 108 ms change does not predict a comparable latency reduction on live calls. This data influenced selection. The [subsequent graph check](../eval/noise_check.py) matched all 13 prior outputs byte for byte across 24 inputs supplied to both graphs.

The [browser and VAD replay](../eval/room_guard.py) simulated a reply in progress after speech at about −24 dBFS. Attenuated speech at −56 dBFS produced starts in 6/6 cases with the original input and 2/6 with the room guard. Quiet speech at −39 dBFS and normal speech at −24 dBFS each produced 6/6 in both conditions. These are starts while waiting, separate from playback stops. In a short playback replay starting with empty history, timely interruptions stayed at 7/12 and false stops on acknowledgments stayed at 0/12. The six faint playback examples and six clicks produced no stops in either condition. The experiment does not establish fewer false stops during actual speakerphone playback.

## Suppression weights and signal quality

The [solver](../training/model/noise_skill.py) fits a bounded spectral gain using one regularized linear solve. The input features reflect local frequency power, adjacent bins, frame energy and an adaptive noise estimate. The model stores ten projection parameters in the graph and its metadata. The lightweight runtime reads them once so each 32 ms packet skips the main encoder. Its maximum observed difference from the graph's gain output was 0.00000024.

[DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet/tree/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b) operates at 48 kHz. The [offline comparison](../training/model/noise_teacher.py) used its frozen encoder and ERB mask decoder on upsampled speech. This is a partial teacher experiment. It excludes the deep filtering decoder. Direct supervision used known speech and added noise. The solver tested teacher fractions 0%, 15%, 35%, 60% and 100%. Lower weighted error is better. The direct fit scored 0.2724, the 15% blend 0.2899 and teacher-only 0.5877. The exported projection uses 0% teacher weight. This comparison cannot establish performance against the complete DeepFilterNet system.

The three Open Yap training conversation groups provided distinct speakers for fitting, calibration and checks. Each group contains two speakers. The 16 fit, eight calibration and six check clips were each used with three synthetic noises and without added noise. They are four-second segments of real speech. The original recordings may contain background sound.

| Added noise | Median signal-to-noise gain | Worst gain | Clips improved |
|---|---:|---:|---:|
| Fan | 4.16 dB | 2.48 dB | 6/6 |
| Hiss | 5.71 dB | 4.35 dB | 6/6 |
| Motor | 5.67 dB | 4.41 dB | 6/6 |

Gain compares input and output squared error against the original aligned speech. Without added noise the filter still changed speech. Median signal-to-distortion ratio was 18.54 dB, worst 11.46 dB. Test word errors before relying on the filter. Local filtering across 3,000 packets used 0.129 ms median and 0.143 ms p95 with 8 ms signal delay. This excludes Node transport, the main encoder, provider latency and playback. There is no new speed win over Smart Turn established here.

## Using the filter

Use a separate filter per caller. Send mono PCM16 little-endian at 16 kHz in 1,024-byte packets. The first 128 output samples are silence. Drain the 128-sample tail at normal completion. Align the combined output by trimming the initial 128 samples for file comparisons. Keep the original synchronous microphone and reference for the live detector.

```python
from cuewise import Cuewise
from cuewise.suppression import NoiseSuppression

model = Cuewise.load("runs/full-v098/room-filter/cuewise-full.onnx", threads=4)
session = model.live()
denoise = NoiseSuppression(model)
for mic, ref, playing in packets:
    events = session.push(mic, ref, agent_speaking=playing)
    speech, _ = denoise.push(mic, ref)
    transcriber.write(speech)
transcriber.write(denoise.finish())
```

```js
import { openNoiseSuppression } from './js/noise-suppression.mjs';
const filter = await openNoiseSuppression({
  model: 'runs/full-v098/room-filter/cuewise-full.onnx',
  python: '.venv-train/bin/python'
});
try {
  for await (const mic of packets) await transcriber.write(await filter.push(mic));
  await transcriber.write(await filter.finish());
} finally {
  filter.close();
}
```

The Node helper starts a local Python process per filter and retains only the suppression parameters and call state after loading. Measure worker count, startup and queue cost before scaling.

## Privacy

The [human speech test](../eval/digit_speech.py) on the revised interruption graph fully suppressed just 6/24 sequences built from [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) recordings from six speakers. It passed 16.8% of nonzero digit samples and muted 47.4% of nonzero samples in timed ordinary words across 30 Open Yap excerpts. The digit clips contain joined isolated English words. The ordinary speech comes from a different corpus. The test measures signal exposure, with no claim about intelligibility. Never send sensitive speech through automatic digit masking on this evidence. For a known private prompt, use [explicit private mode](digit-context.md) on the only outbound stream. The console's noise filter offers no privacy protection.

## Reproduce locally

Run from the checkout with the prior development caches, Open Yap training data, and pinned archives. The [teacher archive](https://github.com/Rikorose/DeepFilterNet/blob/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/models/DeepFilterNet3_onnx.tar.gz) belongs at `runs/full-v098/noise-lab/df3.tar.gz`. Put the [digit archive](https://github.com/Jakobovski/free-spoken-digit-dataset/archive/26eb9aaf76e81b692f806f9140c2d2777410d7a1.zip) at `runs/full-v098/speech-check/fsdd.zip`. Both loaders check SHA-256 before use. Source hashes and results live in `runs/full-v098/protected-repair/` and `runs/full-v098/room-filter/`.

```sh
export PYTHONPATH=training:python:eval
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv-train/bin/python -m model.wide_repair
.venv-train/bin/python eval/repair_validation.py
.venv-train/bin/python eval/digit_speech.py
.venv-train/bin/python -m model.noise_skill
.venv-train/bin/python eval/noise_check.py
.venv-train/bin/python eval/room_guard.py
```

Next, compare word errors and reply cancellations in consented rooms with real competing voices, different microphones, quiet corrections and provider outages. Keep the release evaluation sealed until the development gates pass.
