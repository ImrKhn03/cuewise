# Cuewise Full v0.9.4 · Direct edits and CPU latency

14 December 2026 · Local evaluation

This study starts from [Full v0.9.3](full-v093.md). It uses direct changes to existing weights and graph operations. No encoder or head was trained. The model still processes eight seconds and exposes all eleven outputs, including the streaming voice activity detector. The [measurement record](full-v094.json) contains hashes, selection criteria, failed candidates and both timing runs.

## What changed

**Attention.** Each of the four layers now uses one packed matrix for the query, key and value projections. We concatenated the INT8 columns, their scales and zero points in the original order, then split the projection result before applying the original biases and attention. The unit test reverses every packing step and checks the original arrays. We rejected a different attention kernel because it changed turn, continuation and language scores.

**Echo.** To compare delayed speech spectra, the graph now extracts 41 diagonals from one matrix of dot products. Reference power is summed once per frame and reused at each delay. This changes the order of floating-point sums, so small differences are possible on the echo and interruption path. We changed the echo column of the existing classifier by adding 2.0 to the coefficient for the strongest 600 ms spectral match and subtracting 1.5 from its bias. The change gives more weight to strong playback matches and less to weak matches. The near-copy check and 0.5 decision threshold remain.

**No playback.** Full still uses one ONNX graph. When the Node voice client has no playback samples, it already omits the echo score and the agent cannot use an echo veto. The graph can now avoid those unused comparisons. Hosts that want the raw diagnostic can use `rawEchoWhenSilent: true` in Node. Python preserves the diagnostic by default. Use `cw.predict(pcm, raw_echo_when_silent=False)` to opt out. A varying playback reference forces the echo calculation in the graph, even if the option is off. The optional ONNX input has a default value for compatibility with two-input hosts. ONNX Runtime can log an informational warning that this value is overridable.

## How the weight changes were selected

We tested fixed combinations of existing logits, playback similarities, previous weight directions and biases. The development checks used two earlier room simulations, task and support calls, Open Yap, ten open conversations and playback controls. We required at least as many detections and no additional mistakes in each development group. This is model selection on previously examined data. The search alone cannot establish an accuracy improvement.

A separate replay used the same 43 validation conversations as the v0.9.3 interruption study. Each of 1,505 onsets was scored at 300 and 500 ms with identical underlying audio and simulated room response. The early read cuts the final 200 ms from each mixture. We also created 1,786 room examples from those calls with a fixed sample per recording. Labels are derived from two-channel speech activity and synthetic mixing. They are imperfect. These calls have appeared in earlier experiments. No test split or new paid service was used.

### Echo and interruptions

| Simulated room condition | v0.9.3 | Echo edit |
| --- | ---: | ---: |
| Echoes detected / 656 | 538 | 543 |
| All false echo flags / 1,130 | 24 | 23 |
| Overlapping callers mislabeled echo / 711 | 12 | 12 |
| Echo-only cases stopping playback / 656 | 1 | 1 |

The measured recall rose from 82.0% to 82.8%. The false-positive rate remains 2.04%, above the 1% target. A change of five detections and one false flag is small. This is a regression check on simulated audio, with no claim of a statistically established gain on real speakerphones.

| At each onset | v0.9.3 | Echo edit only | Combined trial |
| --- | ---: | ---: | ---: |
| Interruptions detected at 300 ms / 299 | 58 | 58 | 59 |
| False stops at 300 ms / 1,206 | 60 | 60 | 63 |
| Interruptions detected at 500 ms / 299 | 74 | 74 | 78 |
| False stops at 500 ms / 1,206 | 30 | 30 | 28 |

The combined trial increased the interruption score when the interruption logit exceeded the acknowledgment logit and reduced it on strong playback matches. We rejected that general change because of the extra false stops at 300 ms. Keep automatic playback cancellation off. The model misses most interruptions in this replay.

### Optional timed read

After the general trial failed, we kept the default interruption calculation and added a caller-onset option for the 500 ms read only. This is a follow-up choice informed by the observed timing results. The graph stores both variants. The timed weight column increases the contribution of the difference between the interruption and acknowledgment logits by 0.1, reduces the coefficient on the strongest 600 ms match by 0.75, and adds 0.4 to the bias. It leaves the echo column unchanged. An explicit `overlapMs: 500` in JavaScript or `overlap_ms=500` in Python selects the variant during playback. The original history and reference guards still apply. At 300 ms it retains 58 detections and 60 false stops.

We ran an extra stress check on those same 1,505 onsets with unrelated synthetic playback in place of the conversational partner. Each mixture ends inside one of 16 prerecorded English or Hindi phrases with simulated room echo. We checked the previously selected weights without further fitting.

| 500 ms decision under unrelated playback | v0.9.3 | v0.9.4 default | v0.9.4 timed |
| --- | ---: | ---: | ---: |
| Interruptions detected / 299 | 65 | 66 | 66 |
| False stops / 1,206 | 127 | 127 | 126 |
| Overlaps labeled echo / 1,505 | 255 | 254 | 254 |

The extra test found only one fewer false stop from switching on the timed weights compared with the echo edit alone. The much higher error counts with unrelated playback are an important limit. These onsets and scripted voices have already been examined. They do not establish performance on independent customers, packet loss or real loudspeakers.

## Accuracy checks

We compared 96 microphone clips with and without a playback reference, using short and long inputs from four validation sources. The eight protected outputs were the two turn scores, all 23 language probabilities, phone line, noise, speaking rate, sentence completion and voice activity. Those arrays matched v0.9.3 exactly on all 192 paired checks. Streaming voice-activity scores also matched. The absent-reference optimization kept all ten usable outputs unchanged. We did not score the short scripted Hindi probes as independent evidence or measure first audible speech on a live agent.

We then compared the final export against the echo-only build on the same pairs. An initial implementation selected the weight matrix before multiplication. That changed one acknowledgment probability by 0.00000006 in the first failed comparison. We discarded that implementation. The final graph keeps both matrices fixed and selects the resulting interruption score. All eleven default outputs matched exactly in 192 paired checks. Turning the option on changed 72 interruption scores. The only outputs allowed to change were the interruption and acknowledgment probabilities with playback. A score change need not change the decision.

On the scripted duplex checks, the default graph flagged 24/24 direct playback copies, caught 24/24 scripted interruptions and stopped on 2/24 acknowledgments. A separate room simulation on the echo-only build triggered streaming speech starts on 24/24 playback clips. Its full echo detector recognized 22/24. No final playback stop was issued on those 24 clips. The agent must keep its own cancellation controls.

## Node latency

The final measurements use Node 24 on an Apple M2. Each model has one warm Python worker with four inference threads. Each run cycles through the same 128 eight-second windows after three warm-ups, rotating and reversing request order. Requests are sequential. The client now sends PCM16 audio directly with a small JSON header. Both Cuewise and Smart Turn use this same transport. In a separate comparison, all five Full responses matched the legacy base64 worker except for timing fields.

The client timer includes transport, feature extraction, inference and policy. The worker timer excludes transport. Neither measures how long the caller pauses, queueing under concurrent traffic, or time to first synthesized speech. The playback row uses a second audio buffer for timing. Smart Turn only receives the caller channel and makes a turn prediction. The stricter comparison uses all eleven Full scores on a pause, including the raw echo diagnostic. The ordinary pause path omits that diagnostic when there is no reference. The benchmark checks that the remaining scores, action and reply deadline match.

Each cell lists run 1 followed by run 2. The final graph is 10,351,850 bytes. It has SHA-256 `7b925758539c932923770382d1078f2187f59b2d378577a377d1922763d6f04b`.

| Node request | Median, ms | p95, ms | Worker median, ms | Faster than Smart Turn / 128 |
| --- | ---: | ---: | ---: | ---: |
| Smart Turn v3.2 | 78.29 / 87.31 | 106.60 / 184.00 | 76.77 / 85.77 | — |
| Full v0.9.3 pause | 84.66 / 94.36 | 120.95 / 196.15 | 82.80 / 91.91 | 42 / 44 |
| Full v0.9.4 ordinary pause | 69.38 / 78.93 | 99.21 / 154.98 | 67.44 / 77.93 | 100 / 89 |
| Full v0.9.4 pause, all 11 scores | 81.70 / 91.49 | 133.02 / 178.96 | 80.42 / 88.96 | 53 / 55 |
| Full v0.9.4 with playback | 80.21 / 89.27 | 116.32 / 172.09 | 78.48 / 87.43 | 51 / 56 |

**The all-output speed target remains open.** The ordinary pause path finished first on 189/256 paired requests against Smart Turn. Requiring all eleven scores reduced that count to 108/256. During playback Full finished first on 107/256. These are two passes over the same 128 windows. With all outputs on the pause path, the new model saved about 3 ms at the median compared with v0.9.3 in both runs. It trailed Smart Turn by 3.41 and 4.18 ms. During playback it trailed by 1.92 and 1.96 ms.

The Mac was busy. Its one-minute load average ranged from 11.0 to 12.8 at run boundaries. Smart Turn's own p95 rose from 107 to 184 ms between runs. Treat these as paired measurements under contention. Repeat on an idle target host and under realistic concurrent calls before committing to a latency budget. The next optimization needs to reduce the cost of the active echo and encoder calculations while retaining their scores.

The runtime tests also checked a full window beginning with five seconds of digital silence. It produced the same eleven outputs as the equivalent three-second clip with padding and kept the timed correction inactive. This confirms how the history guard behaves. It does not establish that the noise prediction is accurate on real muted streams.

## Reproduction

Use a fresh checkout with the local artifacts from the previous studies, including the archived activations, speech data and scripted WAVs. Create the new run folder and copy the exact plan string from the record. The scripts use exclusive creation for measurements. Keep completed runs separate.

```bash
source .venv-train/bin/activate
export PYTHONPATH=training:python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python - <<'PY'
from pathlib import Path
import json
root = Path("runs/full-v094")
root.mkdir(parents=True, exist_ok=True)
data = json.loads(Path("docs/full-v094.json").read_text())
for name in ("plan", "late-plan"):
    with (root / (name + ".json")).open("x") as f:
        f.write(data[name + "_file"])
PY
python eval/room_cases.py
python eval/skill_screen.py
python -m model.skill_blend
python -m model.skill_directions
python eval/confirm_blend.py
python eval/late_playback.py
python eval/pack_check.py
python eval/packed_playback.py
python eval/timed_full.py
python eval/timed_check.py
export PRIOR_FULL=runs/full-v093/fused/cuewise-full.onnx THREADS=4 CHECK_RAW=1
export FULL_MODEL=runs/full-v094/timed/cuewise-full.onnx
python eval/node_windows.py | node js/full-latency.mjs > runs/full-v094/timing1.json
python eval/node_windows.py | node js/full-latency.mjs > runs/full-v094/timing2.json
python -m pytest -q tests training/tests training/model/tests
node --test js/*.test.mjs
```

The historical `speed1` and `speed2` records used an intermediate graph, base64 audio and rotating order. On those runs ordinary Full pauses took 29.71 and 30.75 ms versus 30.68 and 31.37 ms for Smart Turn. All eleven raw scores took 32.05 and 32.69 ms. Use the final graph measurements above to evaluate the ZIP. System load and the client changed between builds, so subtracting those times cannot isolate the gain from sending PCM directly.

The source checkout includes `eval/pack_report.py` to verify and assemble the original measurements, including the two archived intermediate timing records. It creates a new report only when the destination is absent. Run `python eval/package_voice.py` to package the verified runtime. The ZIP excludes local recordings and training artifacts.
