# Cuewise Full v0.9.5 · Interruption weight transfer

14 December 2026 · Experimental · Local files only

The [v0.9.4 model](full-v094.md) remains the default. The two experiments in this study use the same eight-second context, eleven outputs, thresholds and host features. Only the explicit 500 ms interruption read can use the transferred weights. The [measurement record](full-v095.json) contains model hashes, both plans, selection details and all comparisons.

## What was copied

We copied the audio front end, causal convolution stack, two GRU layers and five-class intent projection from [Pipecat's backchannel detector](https://huggingface.co/pipecat-ai/backchannel-detector/tree/4896f4774cdf1a9c5b581b0cd4a0c4000e8bb854). The transfer includes 958,805 numeric values in the source weight and feature tensors, including fixed spectral transforms. The source architecture has different hidden coordinates from the Whisper encoder. Copying only its output matrix would give the classifier the wrong input. Each experimental ONNX file therefore contains the connected donor computations and all of Full. There is no second model to serve. Both use a single CPU session.

The donor normally operates in 40 ms steps. We vectorized 25 steps into a one-second read with zero initial state and a fixed speaking-agent context. This approximates agent history. We compared the vectorized path against the original streaming file on 200 frames. The maximum absolute probability difference was below 0.000001. No gradients, optimizer steps, encoder updates or cloud requests were used to produce either model. The development search selected fixed score combinations.

We also inspected the weights and inputs of [bnovikov's classifier](https://huggingface.co/bnovikov/bargein-classifier). Its two-second, 64-band input differs from Full's 80-band input. This study does not score or embed that classifier. Pipecat provides an audio front end in its graph, an advantage for checking the copied weights against the original.

## Development checks

The microphone contains caller speech and simulated room echo. Feeding the raw mixture to the donor failed to improve both playback conditions under the error limits. Two changes together produced an eligible candidate.

1. The Python runtime uses phase correlation to align the recent microphone signal and playback, allowing up to 400 ms of delay. It estimates the playback contribution in each frequency band and attenuates it. If alignment is weak, it keeps the microphone signal. Only the donor sees this filtered audio. Echo detection and the original Full encoder still receive the unaltered signals.
2. The caller onset must be known. At exactly 500 ms the runtime retains the most recent half-second and pads the preceding half-second with zeros for the donor. This prevents earlier agent speech from dominating its context. The original history guard can still suppress the correction when the input starts with a long flat section.

Filtering alone and onset cropping alone both failed the development screen. The full transfer uses both. The graph sums the donor probabilities for a negative response and taking the floor. The first candidate takes the maximum of that sum over the final 25 frames, converts it to log odds, subtracts 1.0 and multiplies by 1.5. It adds that result to Full's interruption logit before the three-way softmax. The threshold is still 0.5 and a detected echo still vetoes cancellation. The host can use only one synchronized waveform per request. Old ONNX callers without the optional waveform retain the earlier readout.

We used three previously examined development groups with 277 interruptions and 586 acknowledgments in total. Each onset was tested once with partner playback and once with unrelated synthetic playback. A separate group supplied 400 playback controls. The first search prioritized gains in both playback conditions, requiring no additional false stops or missed interruptions in any group. When the first transfer increased false stops on the subsequent partner replay, we ran one follow-up selection. That version required a reduction in false stops in every caller development group. It uses the maximum over 15 frames, a factor of 1 and a shift of −1.15. This follow-up is exploratory.

| Development group | v0.9.4 | First transfer | Conservative transfer |
| --- | ---: | ---: | ---: |
| Partner interruptions caught / 277 | 120 | 140 | 124 |
| Partner false stops / 586 | 31 | 31 | 24 |
| Unrelated interruptions caught / 277 | 65 | 102 | 80 |
| Unrelated false stops / 586 | 49 | 44 | 30 |
| Playback controls stopped / 400 | 0 | 0 | 0 |

## Replay on 43 conversations

Each run uses the same 299 interruption and 1,206 acknowledgment onsets. The first two conditions repeat the v0.9.4 mixtures. A third uses different playback offsets, a different mix seed and a later cut within the synthetic utterance. The same callers appear in all conditions. The benchmark must retain or reduce false stops and catch more interruptions in each condition. Pure playback errors must also stay flat or improve. These are counts at a single read, not full-session interruption rates.

The labels derive from human conversation timing. A partner who yields the floor provides information about the eventual label. In an agent stack, synthetic playback can keep going independently of the human caller. The unrelated playback tests help measure this difference. The model receives audio only up to the decision instant. No caller offset or future agent stop enters the donor.

Pipecat's [training data description](https://huggingface.co/pipecat-ai/backchannel-detector#training-data) includes otoSpeech and Open Yap. Callers in this study could have been seen by the donor. Cuewise also used these validation calls in earlier development. The tests establish behavior on these replays only. A trustworthy generalization check needs fresh human speakers, synchronized return audio, annotated interruption intent and the production voice stack.

| Paired condition | v0.9.4 timed | First transfer | Conservative transfer |
| --- | ---: | ---: | ---: |
| Partner interruptions caught / 299 | 78 | 88 | 76 |
| Partner false stops / 1,206 | 28 | 42 | 34 |
| Synthetic interruptions caught / 299 | 66 | 82 | 71 |
| Synthetic false stops / 1,206 | 126 | 95 | 83 |
| Shifted synthetic interruptions caught / 299 | 67 | 82 | 66 |
| Shifted synthetic false stops / 1,206 | 123 | 77 | 73 |
| Playback alone stopped / 656 | 1 | 0 | 0 |
| Playback alone recognized as echo / 656 | 543 | 543 | 543 |

The playback-only control forces the timed decision even though there is no real caller onset. It tests what happens if the host mistakenly signals speech. The unchanged echo count and the reduced false stops measure different outcomes.

### What the changes mean

The first transfer improved detection and reduced false stops in both synthetic playback tests. In the original synthetic mix it recovered 30 missed interruptions and lost 14 that Full had caught. It prevented 62 mistaken cancellations and introduced 31. The change was less favorable in the partner replay, with 25 recovered interruptions, 15 lost, 22 new false stops and only 8 prevented. The conservative transfer caught two fewer interruptions than v0.9.4 on partner playback and caused six additional false stops. Neither qualifies for replacing v0.9.4.

There is a limit to what changing the echo threshold alone could fix. On the partner replay only seven of the 299 labeled interruptions had an active echo veto. With unrelated playback the counts were 23 and 19. Removing every veto would still leave most misses. The donor does not modify the echo output.

### Scripted controls

Two existing synthetic voices read one interruption and one acknowledgment in each language. Each phrase was mixed repeatedly with different simulated playback. A preceding phrase provided audio history, and each window ended 500 ms after the scripted onset. All cells show counts of interruption decisions. Larger counts are desirable only on interruption rows.

| 24 cases per row | v0.9.4 | First transfer | Conservative transfer |
| --- | ---: | ---: | ---: |
| English interruption | 16 | 17 | 17 |
| English acknowledgment | 0 | 0 | 0 |
| English playback alone | 0 | 0 | 0 |
| Hindi interruption | 8 | 9 | 8 |
| Hindi acknowledgment | 0 | 1 | 0 |
| Hindi playback alone | 1 | 1 | 1 |

Pipecat describes the donor as English-only. These repeated scripted checks provide no reliable Hindi coverage estimate. The earlier untimed scripted check remained unchanged for both transfers, with 24/24 interruptions caught, two mistaken stops on 24 acknowledgments and zero stops on 24 direct playback examples.

## Latency

The strict comparison uses one request per model on the same 128 eight-second audio windows, alternating request order and reversing the starting order on the second pass. Each model has a separate warm worker with four threads on the Apple M2. Both use the same Node client, including PCM transport, preprocessing and policy. This is a pause decision with no playback. We requested and validated all eleven Full outputs, including the raw echo diagnostic. The optional interruption branch is inactive on pauses.

| Equal-request comparison | Run 1 median / p95, ms | Run 2 median / p95, ms |
| --- | ---: | ---: |
| Smart Turn v3.2 | 21.12 / 25.14 | 21.31 / 26.15 |
| First transfer, all outputs | 21.87 / 28.09 | 21.54 / 26.09 |

Full finished first in 62/128 and 66/128 pairs. Its median trailed by 0.75 and 0.23 ms. There is no reliable speed lead.

A separate mixed workload exercised all runtime paths on those windows. The timed calls included an artificial delay of 100 ms and mixed playback. Mixing took place before the timer. Filtering, the extra donor computations and buffer transport were included. These results time the calculation after the audio has arrived. They exclude the 500 ms of caller speech, queueing and response synthesis.

| Mixed workload | Run 1 median / p95, ms | Run 2 median / p95, ms |
| --- | ---: | ---: |
| Smart Turn pause | 29.98 / 33.75 | 31.26 / 35.39 |
| First transfer, ordinary pause | 26.09 / 31.67 | 28.08 / 34.43 |
| First transfer, all outputs on pause | 25.43 / 33.98 | 27.95 / 35.78 |
| First transfer, ordinary playback | 30.74 / 35.26 | 32.16 / 36.33 |
| v0.9.4 timed playback | 32.20 / 38.67 | 33.86 / 37.46 |
| First transfer, timed playback | 33.85 / 44.67 | 35.33 / 39.49 |

The donor added 1.65 and 1.47 ms to median timed playback compared with v0.9.4. The mixed workload sends four requests to the experimental worker, two to the prior worker and one to Smart Turn per cycle. The resulting differences in worker activity make the equal-request comparison more useful for deciding whether Full beats Smart Turn. Neither workload establishes live voice-agent latency.

## How to test locally

Use the current checkout. Keep cancellation disabled while logging. The first candidate is available at `runs/full-v095/candidate/cuewise-full.onnx`. The second is at `runs/full-v095/conservative/cuewise-full.onnx`. Each path contains a complete standalone graph. Use the provided runtime to construct the filtered donor waveform.

```js
import { loadFull } from './js/voice.mjs';

const voice = await loadFull({
  python: '.venv-train/bin/python',
  model: 'runs/full-v095/candidate/cuewise-full.onnx',
  threads: 4
});
const call = voice.call();
try {
  // Both mono 16 kHz PCM16 buffers end exactly 500 ms after confirmed caller onset.
  const result = await call.predict(mic, { agentSpeaking: true, agentAudio, overlapMs: 500 });
  console.log(result?.cue.barge_in, result?.cue.echo);
} finally {
  call.close();
  await voice.close();
}
```

For Python, use `Cuewise.load(path, threads=4)` and pass `agent_speaking=True, agent_audio=playback, overlap_ms=500` to `predict`. Omit the timing input if the onset is unknown. VAD events can lag actual speech and can be caused by speakerphone echo. A VAD start alone is insufficient evidence to stop playback.

## Reproduction in the research checkout

Use a fresh run folder with the local validation manifests, paired audio, v0.9.4 graph and previously generated scripted clips. The pinned Pipecat FP32 file belongs at `~/.cache/cuewise/outside/pipecat-ai_backchannel-detector/backchannel-fp32.onnx`. Its SHA-256 must match the plan. The scripts use exclusive creation for results. Run separately from other benchmarks.

```bash
source .venv-train/bin/activate
export PYTHONPATH=training:python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python - <<'PY'
from pathlib import Path
import json
root = Path("runs/full-v095")
root.mkdir(exist_ok=True,parents=True)
for name,body in json.loads(Path("docs/full-v095.json").read_text())["plan_files"].items():
    with (root/(name+".json")).open("x") as f:
        f.write(body)
PY
python -m model.intent_copy
python eval/intent_screen.py
python eval/intent_clean.py
python -m model.intent_select
python -m model.intent_build
python eval/intent_replay.py
python -m model.intent_conservative
python eval/intent_followup.py
python eval/intent_scripts.py
python eval/intent_scripts.py --conservative
export THREADS=4 CHECK_RAW=1
export FULL_MODEL=runs/full-v094/timed/cuewise-full.onnx PRIOR_FULL=runs/full-v093/fused/cuewise-full.onnx
for i in 1 2; do
  python eval/node_windows.py | node js/full-latency.mjs > runs/full-v095/control$i.json
done
export FULL_MODEL=runs/full-v095/candidate/cuewise-full.onnx PRIOR_FULL=runs/full-v094/timed/cuewise-full.onnx
export CHECK_INTENT=1
for i in 1 2; do
  python eval/node_windows.py | node js/full-latency.mjs > runs/full-v095/timing$i.json
done
for i in 0 1; do
  python eval/node_windows.py | REVERSE=$i node js/intent-pair.mjs > runs/full-v095/pair$i.json
done
python -m pytest -q tests/test_runtime.py tests/test_worker.py tests/test_vad.py training/model/tests/test_pack_full.py training/model/tests/test_intent_copy.py
node --test js/*.test.mjs
```

Use `python eval/intent_report.py` with an absent destination to verify the graph, input, code and timing hashes and assemble the measurement file. Attribution for the experimental weights is in [NOTICE](../NOTICE).
