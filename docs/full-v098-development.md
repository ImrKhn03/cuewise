# Full v0.9.8 development results

18 December 2026 · [Release plan](v1-release-plan.md) · [Evaluation baseline](full-v097.md)

Keep v0.9.7 as the default. The experimental model runs in Python and Node with the same eight-second input, 11 outputs and 48 language labels. It misses the speed and device echo targets. No fresh confirmation recordings were used. The development scores below influenced the choice of weights.

## Language

Claude's [stage](../training/model/style_build.py) integrated the existing style-b projection. It improved both CommonLanguage groups but lost previously correct predictions on several older checks. The [guarded projection](../training/model/wide_guard.py) retains the 82 original columns and adds 24 columns with a recording-style score folded into the weights and biases.

| Correct labels | v0.9.7 | Style-b stage | Combined development |
|---|---:|---:|---:|
| CommonLanguage, 2,273 | 839 | 1,428 | 1,312 |
| Augmented CommonLanguage, 1,518 | 219 | 463 | 396 |
| Additional short clips, 1,490 | 890 | 936 | 890 |
| Additional full clips, 1,490 | 1,432 | 1,439 | 1,432 |
| Older three-second check, 1,152 | 1,102 | 1,055 | 1,102 |
| Indic subset of that check, 336 | 330 | 319 | 330 |
| European subset, 648 | 611 | 582 | 611 |
| Phone check, 524 | 406 | 405 | 406 |

The combined edit lost 44 previously correct labels within CommonLanguage and its augmented group. Net gains were 473 and 177. Outside those groups it preserved all previously correct labels in the checks against both the pre-refit and shipped weights. Older checks overlap previous fitting data and only track regressions. The subsets overlap the overall totals.

## Interruptions and echo

The [interruption solve](../training/model/wide_margin.py) changed the 800 ms live projection. The 500 ms and supplied-onset weights stayed identical. On 430 device playback development scenarios including acknowledgments, timely stops rose from 60 to 61. False stops stayed at 22 and mistimed stops at 9. Other live development groups were flat. These results do not justify automatic hang-up or cancellation.

The [echo edit](../training/model/wide_echo_residual.py) adjusted the waveform weights and internal cutoff from 0.718 to 0.710. Across six development device groups, leaving out the corresponding devices during each fit, echo detections rose from 1,112 to 1,124 of 1,413. False echo flags stayed at nine. The weakest group reached 169/232 (72.8%) against an 80% target. These are fold estimates used to select the recipe. The combined file uses the refit on all development devices.

## Client checks and latency

[Live validation](../eval/wide_validation.py) checked 63 development cases, including changed decisions and echo-only cases that triggered reads. All 120 reads matched the expected timing, action and scores within 0.0001. On 24 pause inputs the other ten outputs matched v0.9.7 bit for bit. Language probabilities agreed with the independent projection within 0.000006. The Indic profile passed 12 additional numerical checks.

[Node benchmark](../js/live-pair.mjs) on Apple M2, four threads, raw echo enabled, three warm-ups and the same 128 development windows per round. Reversed order in round two. Times measure warm client calls. Voice detection, waiting for silence, transcription, generated replies and playback add separate delays.

| Round | Full median / p95 | Smart Turn median / p95 | Faster Full requests |
|---|---:|---:|---:|
| 1 | 20.114 / 23.778 ms | 19.567 / 22.965 ms | 64/128 |
| 2 | 20.348 / 24.889 ms | 19.921 / 25.188 ms | 64/128 |

## Run locally

The build requires the existing development caches and weight records. The separate model path keeps the evaluation baseline unchanged. The Node demo uses a tone to check the interface. It makes no provider requests.

```sh
export PYTHONPATH=training:python:eval
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export FULL_MODEL=runs/full-v098/development/cuewise-full.onnx
.venv-train/bin/python -m model.wide_build
.venv-train/bin/python eval/wide_validation.py
node js/try-full.mjs --demo
for round in 0 1; do
  .venv-train/bin/python eval/node_windows.py | node js/live-pair.mjs raw "$round"
done
```

The graph SHA-256 is `2be4dc0d5dfe0546cd846fe084a4a1ee2a172c7222e7e232b29370c859627cf1`. Local records beside the graph include `build.json`, `numeric.json` and `raw-{0,1}.json`. Selection records live under `runs/full-v098/` in `language/guarded.json`, `intent/margin-live.json` and `echo/residual.json`.

Next, separate missed speech starts from low interruption scores on development calls. Target the weakest echo group while protecting overlapping callers. Profile the encoder and client overhead before another paired run. Keep the reserved speakers and devices for the frozen candidate.
