# Cuewise Full v0.9.2 voice-agent audit

14 December 2026 · Research validation

**Use this build for local evaluation.** The single eight-second model in `runs/full-v092/client/cuewise-full.onnx` retains ten audio outputs. It weighs 10,242,787 bytes. The [measurement record](full-v092.json) includes the model hash, frozen plans, earlier unsuccessful edit and final replay. Keep automatic playback cancellation and language routing off. The original [v0.9.1 model](full-v09.md) is available for rollback by specifying its path.

Full made 57 fewer cut-ins than Smart Turn in 392 mid-turn pauses on new speakers. That result comes from the existing turn model and timer. The new weights address echo and interruptions. They protect more overlapping callers but miss more echoes. Smart Turn decides sooner when allowed the same repeated reads. Interruption detection remains unreliable.

## Fixed timers and dependence between replays

The [revised v0.9 study](full-v09.md) adds the fixed-timer rows. The [audit data](timer-audit.json) preserve the first replay, the follow-up and the 17-conversation development set. Each audit matched the original recording and label hashes. The original 26-conversation follow-up reused 42 speaker IDs from the first replay. A different pause ID did not give us a new speaker.

The conversation clock starts at the end of the caller's speech. A fixed timer sends a reply only when silence lasts longer than the timer. Every missed end costs 1,500 ms. For the matched comparison we select the integer wait between 200 and 1,500 ms whose penalized mean delay is closest to the reference, using only actual end pauses. Fixed 800 ms is the preselected competitor.

## New speaker screen

We used [otoSpeech full-duplex 280h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h) at revision `2414bdaaa9c9ea8e189f5baae4b736a0fa3a759e`. No test split was opened. We excluded previously used speaker IDs and sessions from 298 local conversations, checked IDs and potential profile matches against the task corpus, and allowed each new ID into only one pair. These checks cover the available corpus metadata. They cannot rule out unknown overlap with an outside model's pretraining.

The first five source shards yielded three eligible conversations. Before any new model scores were inspected we extended the screen by 30 shards. We read the metadata first and fetched only eligible audio for that extension. The resulting ten conversations represent 20 speaker IDs. Labels came from the existing two-channel Silero activity and overlap rules. Some labels, especially short acknowledgments, can be wrong.

We froze the v0.9.1 turn graph and its settings before screening. The primary comparison is fewer cut-ins at no higher mean decision delay against both Smart Turn and the 800 ms timer. Each call supplies up to 50 clean pauses longer than 200 ms in order of hashed IDs. The first three calls also appear as a separate subset. The intervals resample the ten conversations, with 4,000 paired draws. They are estimates from a small set of open English conversations. They exclude speech recognition, model compute and actual playback.

### Decisions on the ten new conversations

| Policy | Cut-ins / 392 ↓ | Mean wait ↓ | Endings by 500 ms / 108 ↑ | Missed endings ↓ | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smart Turn v3.2, one read | 178 | 694 ms | 67 | 3 | 1,500 ms |
| Fixed 800 ms | 138 | 813 ms | 0 | 2 | 800 ms |
| Fixed 637 ms, matched to Full | 186 | 637 ms | 0 | 0 | 637 ms |
| **Cuewise Full** | **121** | **637 ms** | **66** | **2** | **1,500 ms** |

The first three conversations alone yielded 36/106 cut-ins for both Full and the 800 ms timer and 38/106 for Smart Turn. Across all ten calls the primary comparison passed on point estimates. Full cut in 30.9% of the time against 45.4% for Smart Turn, a 32.0% relative reduction. The paired 95% interval was 6.4–23.4 percentage points fewer cut-ins. The mean wait difference ranged from 177 ms faster to 46 ms slower. The data do not establish faster replies than Smart Turn. Against the 800 ms timer Full made 0.8–8.0 percentage points fewer cut-ins and saved 111–237 ms on average. A fixed timer had a much shorter long tail. Matching the mean on this sample is descriptive.

The original comparison asks Smart Turn once at 200 ms, accepting a score above 0.5. Full can read at 200, 500, 800 and 1,200 ms when no earlier timer has fired. Both policies stop at 1,500 ms and cancel a pending reply on resumed speech. This compares two host policies using the same audio. It gives Full more chances to reconsider a decision.

**Secondary check with equal read opportunities.** We replayed the final v0.9.2 file on the exact 500 pauses. Both original rows were reproduced. When Smart Turn could also read at 500, 800 and 1,200 ms using the same 0.5 threshold, it made 194/392 cut-ins, missed one ending and decided in 558 ms on average. It handled 80/108 endings by 500 ms. Full avoided 73 cut-ins but averaged 79 ms longer, with a paired 95% interval of 4–156 ms longer. Full used 909 predictions, repeated Smart Turn used 833 and the original Smart Turn policy used 500. This extra analysis came after the primary comparison. A real host also pays the inference costs below.

## Room echo and interruption training

We extracted hidden activations from one eight-second Full graph. The training split provided 1,800 simulated echo examples plus 1,000 overlap events at 500 ms, each heard clean and with simulated echo. No newly fetched recordings or ElevenLabs clips entered the fit. The correction uses 96 echo features, 64 interruption features, the original echo and three floor logits, and the best playback similarity over 600 ms and 100 ms. The output adds a correction to the learned echo logit and the interruption logit before their respective sigmoid and softmax. The original near-copy guard still has final say on a direct playback match.

The initial selection limited caller vetoes only on development audio. That setting would have flagged 9/502 overlapping callers in the fitting sample. We also required a maximum of 0.5% there before freezing. The development requirement was at most 0.75% of overlapping callers vetoed, echo recall of at least 80%, and no increase in other false flags. Those checks select a candidate. They provide no estimate of independent performance.

The floor correction must maintain interruption counts on both clean and mixed development examples and add at most one false stop per condition. The selection score values each avoided false stop at two additional interruptions caught. The prior floor weights are retained if the edit misses this screen. Evaluation uses one decision per 500 ms onset, with a 0.5 threshold. Room echoes, delays, and background noise are simulated even when the two speakers are real.

We fitted **332 weights and two biases** by regularized logistic regression, keeping the existing encoder and classifiers. The 166 inputs produce two additive corrections. On 40 development windows the largest difference between the offline computation and the first export was below 0.000001. All checked turn, continuation, sentence, phone, noise, rate and top language outputs were unchanged. On the mixed development examples the first edit caught 108/224 interruptions, up from 101, and stopped on 14/338 acknowledgments, down from 20.

### Regressions and the final guard

The first edit missed five of 24 short scripted interruptions and stopped on four acknowledgments, up from two. On the ten new calls without playback audio, false stops rose from 16 to 27 out of 248. The shortest training history was 3.764 seconds. The exported graph now skips the interruption correction when the playback spectrum is flat or the first 498 microphone frames are constant. In an eight-second window that excludes roughly three seconds or less of actual signal. A long initial mute can also cause this fallback. The original interruption classifier still runs. We retained the learned echo correction.

We made this change after inspecting the scripted and new-call results. **The final skill counts are replays on examined data.** The turn policy remained frozen. The older overlap and echo examples come from development sources, some used for selection. Clean and mixed copies share onsets.

| Echo check | Full v0.9.1 | Full v0.9.2 |
| --- | ---: | ---: |
| Earlier simulated room echoes detected ↑ | 203/222 | 187/222 |
| Earlier overlapping callers labeled echo ↓ | 5/211 | 0/211 |
| Earlier false positives across all negatives ↓ | 15/418 | 7/418 |
| New simulated room echoes detected ↑ | 201/238 | 193/238 |
| New overlapping callers labeled echo ↓ | 11/301 | 2/301 |
| New false positives across all negatives ↓ | 21/443 | 6/443 |
| New echo-only cases that stopped playback ↓ | 2/238 | 0/238 |

The overlap-only rate fell from 3.65% to 0.66% on the new calls. The broader false-positive rate is **1.35%**, above the 1% requirement. Four of the six false flags were agent speech without audible echo. Recall was 81.1%, just above the 80% target. These are simulated room responses. The recorded-call requirements remain open.

| Decision at 500 ms | Interruptions caught, old → new | Acknowledgments stopping playback, old → new |
| --- | ---: | ---: |
| Earlier, clean | 19 → 19 of 28 | 3 → 3 of 45 |
| Earlier, simulated echo | 19 → 18 of 28 | 2 → 3 of 45 |
| New calls, clean | 11 → 11 of 53 | 16 → 16 of 248 |
| New calls, simulated echo | 3 → 9 of 53 | 14 → 16 of 248 |

On the earlier 384 windows pooled across reaction times, mixed interruption detections stayed at 62/143 while false stops fell from 17 to 14 of 241. The one-read result at 500 ms above is more relevant to playback. On the new calls with simulated echo the candidate missed 44 of 53 interruptions. Both the labels and the speaker mix warrant investigation before another fit.

### Scripted checks

The final graph restored all 24/24 scripted interruptions, stopped on 2/24 acknowledgments and left all 24 direct playbacks alone. At 200 ms it got 7/8 English and 4/8 Hindi turn labels right. It proposed a reply before the timeout on 3/4 unfinished Hindi phrases and recognized Hindi in 4/8 clips. These probes use two synthetic voices. They cannot establish how Hindi or Hinglish performs on real calls. No new synthesis was needed.

## Muted streams

Each of 43 conversations supplied one full eight-second window, repeated with added noise at 0–15 dB SNR. We digitally muted the prefix after adding noise. The gate tests whether spectra remain constant across the first ten frames. Both zero padding and a sufficiently long muted prefix satisfy that condition. The log-mel input alone cannot distinguish two identical buffers.

| Muted prefix | Short path / 86 | Added noise detected / 43 | Long path alone / 43 | Original windows flagged / 43 |
| --- | ---: | ---: | ---: | ---: |
| None | 6 | 43 | 43 | 0 |
| 50 ms | 6 | 43 | 43 | 0 |
| 200 ms | 86 | 42 | 42 | 0 |
| 1,000 ms | 86 | 43 | 41 | 0 |

The switch did fire on long buffers. We retained it because the paired check did not show worse aggregate accuracy. Recorded packet loss, open-mic noise and actual hardware muting remain untested.

## Host changes

Python and Node now resolve the same recommended interruption threshold from model metadata. The packaged models specify 0.5. An explicit override takes precedence, including 0.7 or zero. A file without a recommendation uses 0.7. At the old Python setting the earlier model caught 48/143 clean interruptions and stopped on 1/241 acknowledgments. At 0.5 it caught 81/143 and stopped on 9/241.

Both clients ignore echo as a reason to suppress interruptions when playback is missing or silent. Python keeps the raw score for analysis. The Node wrapper hides it.

The Node wrapper cancels superseded queued windows before inference, copies waiting buffers and drops stale answers already in flight. The default uses one request at a time. The optional `parallel` setting shares the same ONNX session across prediction threads, preserving the response order. The caller still owns VAD, reply timers and playback cancellation. The single model retains all ten audio outputs. Drafts, provider settings and recording review continue to use host transcripts.

## Node request latency

A warmed worker ran on this Apple M2 under Node 24.14.0 with four CPU inference threads. We rotated the order of 128 paired eight-second windows after three warm-ups. Wall time includes transporting PCM to Python, feature extraction, inference, policy and the reply to Node. The playback condition uses another buffer to represent extra audio traffic. These times exclude voice detection and all downstream services.

| Condition | Median | p95 |
| --- | ---: | ---: |
| Smart Turn v3.2 | 40.40 ms | 55.59 ms |
| Full v0.9.2 | 42.38 ms | 54.29 ms |
| Full v0.9.2 with playback | 45.83 ms | 55.97 ms |

The earlier v0.9.1 measurements of 22.49 ms and 21.80 ms for Smart Turn describe a different run. In a second comparison today that also included the older graph, median requests took 42.01 ms for Smart Turn, 43.71 ms for Full v0.9.1 and 45.08 ms for Full v0.9.2. The new model missed the 25 ms target. Compare within each run because host load varied.

| One worker, 128 requests per setting | Single caller p95 | Four synchronized callers p95 | Eight synchronized callers p95 | Throughput at eight |
| --- | ---: | ---: | ---: | ---: |
| One request at a time, four threads | 41.92 ms | 165.37 ms | 318.65 ms | 25.10/s |
| Two simultaneous requests, two threads | 48.04 ms | 158.75 ms | 279.84 ms | 29.13/s |

Two simultaneous requests reduced the eight-caller p95 by about 12% but increased the single-caller p95. This test also changed the inference thread count. Keep the serial default until the live workload is known. These synchronized bursts measure queueing under load. Actual time to the first audible word remains unmeasured.

## Reproduction

Use the existing local corpora and the v0.9.1 artifacts with the training environment. The run directory contains the two prespecified plans and immutable results. Use a fresh checkout with empty runs/full-v092 and training/data/full_v092_val directories for a rerun. Keep the current run intact. The two data preparation modules require the existing dataset access and VAD file. They use a separate validation folder. The scripted replay reuses local WAVs without contacting ElevenLabs.

```bash
source .venv-train/bin/activate
export PYTHONPATH=training:python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python - <<'PYTHON'
from pathlib import Path
import json
root = Path("runs/full-v092")
root.mkdir(parents=True, exist_ok=True)
report = json.loads(Path("docs/full-v092.json").read_text())
for key in ["plan", "extension"]:
    with (root / (key + ".json")).open("x") as f:
        f.write(report["plan_files"][key])
PYTHON
python eval/confirm_timers.py
python -m model.fresh_calls
python -m model.fresh_extend
python eval/fresh_turns.py
python eval/muted_noise.py
python -m model.duplex_features
python -m model.duplex_fit
python -m model.duplex_build
python eval/voice_check.py --duplex
python eval/fresh_skills.py
python -m model.duplex_guard
python eval/voice_check.py --guarded
python eval/fresh_skills.py --guarded
python eval/old_overlap.py
python eval/compare_cadence.py
python -m pytest -q tests training/tests training/model/tests
node --test js/*.test.mjs
export FULL_MODEL=runs/full-v092/client/cuewise-full.onnx
python eval/node_windows.py | node js/full-latency.mjs > runs/full-v092/client/node.json
python eval/node_windows.py | PRIOR_FULL=runs/full-v09/voice/cuewise-full.onnx node js/full-latency.mjs > runs/full-v092/client/control.json
python eval/node_windows.py | THREADS=4 PARALLEL=1 node js/full-concurrency.mjs > runs/full-v092/client/concurrency-1.json
python eval/node_windows.py | THREADS=2 PARALLEL=2 node js/full-concurrency.mjs > runs/full-v092/client/concurrency-2.json
```

The original source checkout also includes `eval/full_report.py` for assembling a new measurement record and `eval/package_voice.py` for making the ZIP. They refuse to overwrite an existing record or archive. Run them in a separate checkout with a fresh report destination after verifying the replay files.
