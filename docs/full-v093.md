# Cuewise Full v0.9.3 · Speech detection and interruption weights

14 December 2026 · Local evaluation

**The same ONNX file now supplies 11 audio outputs.** The new voice activity detector (VAD) reports when the microphone contains speech. The existing turn and interruption policies decide what the agent should do. For evaluation, log events alongside the current agent and keep automatic playback cancellation and language routing off. See [usage in both clients](../README.md), the [measurement record](full-v093.json) and the [previous turn audit](full-v092.md).

## Weight changes

The previous eight-second encoder stayed frozen. We added a speech classifier with 20,161 parameters after folding batch normalization into five temporal convolutions plus the output projection. We trained it from scratch with Silero probabilities as targets. The final direct weight edit changed 166 entries in the interruption column of `duplex.weight` and the corresponding bias in `duplex.bias`. The echo column stays byte-identical. Training and the direct edit are distinct steps.

The interruption experiment used 2,800 training onsets with simulated playback echo, including 1,600 from the open otoSpeech corpus, plus 400 playback controls. The candidate adds a regularized linear correction to the existing interruption score before the three-way softmax. That also changes the normalized acknowledgment score. The prior guards still bypass the edit for missing playback and short histories. The interruption threshold remains 0.5.

The selection considered corrections with and without seven summaries of speech activity. It penalized false stops twice as much as missed interruptions, gave extra weight to gains on the ten open conversations, and limited regressions by source. Only two candidates qualified. The winning correction gave all seven summaries zero weight. This allowed an exact algebraic merge into the existing matrix. The graph no longer needs the eight extra operations from that trial. Floating-point rounding can still change borderline decisions.

The development results were mixed. On the ten open conversations used for selection, interruptions caught rose from 9/53 to 11/53 with 16/248 false stops. On the task and support sample, detections fell from 43/80 to 42/80 and false stops rose from 9/206 to 11/206. Open Yap detections rose from 65/144 to 66/144 and false stops fell from 5/132 to 4/132. Playback-only false stops fell from 3/400 to 1/400.

## Frozen interruption comparison

We held out all 1,505 eligible acknowledgment and interruption onsets across 43 otoSpeech validation calls from this fit and selection. Those calls had appeared in earlier turn experiments. Each onset contributed one read at each horizon. The early read truncates the same mixture by 200 ms. Labels describe a speaker taking the floor or giving a short acknowledgment, based on speech activity in two separate tracks. The labels are approximate. Playback and room effects are simulated. We have no results from actual speakerphones or human-labeled agent interruptions in this comparison.

| Read after onset | Earlier Full caught / 299 | New Full caught / 299 | Earlier false stops / 1,206 | New false stops / 1,206 |
| --- | ---: | ---: | ---: | ---: |
| 300 ms | 48 | 58 | 70 | 60 |
| 500 ms, primary | 68 | 74 | 34 | 30 |

The primary criterion was more detections with no increase in false stops. At 500 ms the change gained seven detections and lost one. It corrected eleven false stops and introduced seven others. Across 4,000 paired resamples of conversations the 95% interval for recall improvement was 0.35 to 3.74 percentage points. For false stops the interval ranged from 1.12 points lower to 0.35 higher. **The candidate still missed 225/299 interruptions at 500 ms.** These results do not establish safe automatic cancellation.

## Voice activity

We used 40 seconds from each of 224 training tracks, 24 development tracks and 20 evaluation tracks. The 20 tracks come from ten calls excluded from the VAD fit and gain selection. The interruption experiment used other labels from these calls during development. The VAD learned from the local Silero teacher. Each check compares 25,000 consecutive 32 ms packets with the teacher's thresholded labels from the original audio. The same packets are reused in each condition. Treat the figures as agreement with a teacher on a small sample. A packet is neither an independent speaker nor a turn.

| Microphone audio | Speech frames found / 4,175 | False speech flags / 20,825 | F1 |
| --- | ---: | ---: | ---: |
| Original | 4,079 (97.7%) | 1,209 (5.8%) | 86.2% |
| Added noise, 10 dB SNR | 3,963 (94.9%) | 782 (3.8%) | 88.9% |
| Level reduced 20 dB | 3,904 (93.5%) | 392 (1.9%) | 92.2% |

On the development calls, short-window normalization amplified quiet audio. The initial false-positive rate was 16.7%. Limiting gain reduced it to 9.6%. We then compared six level and spectral floor settings on every fifth packet of those development calls, scoring original, quieter and noisy versions equally. The selected streaming settings limit gain to 50 and clamp normalized mel values below −0.25. The shorter history and these settings give streaming scores a different calibration from the full graph. The last 32 ms of exact digital silence returns zero immediately. A separate white-noise control still caused one false speech segment. Digital silence and a 60 Hz hum caused none.

The streaming API reports speech after 64 ms of consecutive positive evidence and a pause after 96 ms below 0.35. Packet boundaries affect the timing. All 24 scripted English and Hindi utterances produced both events, including four short acknowledgments. The first start event on these tightly trimmed clips occurred at 64–128 ms. These are regression checks on two synthetic voices. The Hindi turn, language and sentence classifiers are unchanged. The earlier 4/8 Hindi turn result remains an open issue.

### Playback and caller overlap

A synchronized reference allows the client to check for a delayed digital copy in the latest 96 ms of microphone audio. The check searches up to 400 ms of delay and verifies the latest 32 ms separately. The first implementation missed copies near call start because the reference buffer was short. It triggered on 19/24 scripted playbacks. Padding missing history with silence fixed that regression. A repeat on those same script mixtures gave the following results.

| Condition | Speech starts | Interrupt actions on final read |
| --- | ---: | ---: |
| Direct playback alone with reference | 0/24 | 0/24 |
| Direct playback with a scripted interruption | 24/24 | 24/24 |
| Direct playback with a scripted acknowledgment | 24/24 | 2/24 |
| Simulated room echo alone with reference | 24/24 | 0/24 |

Without the reference, the VAD triggered on all 24 direct playback clips. Reflections and distortion also defeated the streaming check. The full graph flagged 22/24 simulated room echoes at clip end. We did not measure continuous playback decisions throughout those clips. A VAD start alone can cause a false stop if wired directly to cancellation.

## Latency on an Apple M2

The final packaged graph reproduced both sets of interruption counts across all 3,010 reads. On 62 paired spot checks the maximum absolute difference between trial and merged interruption or acknowledgment probabilities was 0.00000036. The final file is `runs/full-v093/fused/cuewise-full.onnx` (10,325,029 bytes). The streaming agreement study used the trial's identical VAD parameters. Both clients were compared on the final file. All 1,000 packet results agreed within 0.000001, including state and event timestamps.

| Node request | Median | p95 |
| --- | ---: | ---: |
| Streaming microphone VAD | 0.50 ms | 0.61 ms |
| Streaming VAD with a synchronized reference | 0.70 ms | 0.99 ms |
| Full v0.9.3, pause | 46.61 ms | 57.18 ms |
| Full v0.9.3 during playback | 48.55 ms | 66.33 ms |
| Full v0.9.2, pause | 46.63 ms | 58.25 ms |
| Smart Turn v3.2, pause | 41.90 ms | 54.60 ms |

The VAD benchmark used 490 timed packets per condition after ten warm-ups on one track. The timing reference was an identical second channel. The full benchmark used 128 rotating paired requests after three warm-ups with four inference threads. Each benchmark ran one request at a time. This measures a warmed round trip through the local Python worker. A 0.50 ms computation still needs audio to arrive and the start rule needs at least 64 ms of evidence. A busy worker can also queue requests. The direct edit maintained roughly the same Full latency as the parent and missed our 25 ms target. The previous Smart Turn cut-in comparisons used the prior host VAD. We have not verified end-to-end reply timing with the new VAD driving the stack.

## Execution and reproducibility

The Python runtime reads the six convolution layers from the same file once when loading Full. It evaluates only their last valid position using NumPy for each packet. The Python `onnx` package is now required to read the tensors. The ONNX graph also returns the speech score on each full prediction. Evaluating the exact same mel inputs through both paths gave a maximum absolute score difference below 0.000001 on 16 checks. The streaming benchmark uses the client normalization described above.

To reproduce from the source checkout, use a fresh run directory, the v0.9.2 graph, original local corpora, additional validation recordings, local Silero teacher and existing scripted recordings. The earlier diagnostic files in the record preserve superseded runtime settings. Replaying the final code reproduces the final configuration. The scripts refuse to overwrite existing run artifacts.

```bash
source .venv-train/bin/activate
export PYTHONPATH=training:python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python - <<'PY'
from pathlib import Path
import json
work = Path("runs/full-v093")
work.mkdir(parents=True, exist_ok=True)
with (work / "plan.json").open("x") as f:
    f.write(json.loads(Path("docs/full-v093.json").read_text())["plan_file"])
PY
python -m model.activity
python -m model.activity_build
python eval/vad_gain.py
python -m model.overlap_cache
python -m model.overlap_fit
python -m model.activity_full
python eval/overlap_confirm.py
python -m model.activity_select
python eval/vad_replay.py --split check --model runs/full-v093/client/cuewise-full.onnx
python eval/fold_activity.py
python eval/vad_playback.py
python eval/vad_node.py
python eval/node_windows.py | PRIOR_FULL=runs/full-v092/client/cuewise-full.onnx node js/full-latency.mjs > runs/full-v093/node-final.json
python -m pytest -q tests training/tests training/model/tests
node --test js/*.test.mjs
```

The assembled report and runtime ZIP use `eval/activity_report.py` and `eval/package_voice.py` in a clean output location. We did not access a test split, deploy a model, request new speech synthesis or change an earlier checkpoint.
