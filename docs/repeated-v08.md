# Cuewise v0.8 weight edits and reply timing

13 December 2026 · Local validation · No release changes

**Historical four-second experiment.** The active [Full evaluation](full-v092.md) uses one eight-second graph for every audio capability. The raw models, weights and study outputs are local under `runs/repeated-v08`. The [measurement record](repeated-v08.json) includes hashes.

## What changed in the weights

- **Smaller encoder.** [Narrow](../training/model/narrow.py) removed 512 of the 1,536 feed-forward channels in each of four layers. It copied the retained input weights and adjusted the output weights and bias with a regularized least-squares solve on 192 training pauses. Only 16 of the 95 checkpoint tensors changed. The checkpoint fell from 8,154,886 to 6,579,974 parameters, a 19.3% reduction. The four-second context, attention, pooling and trained heads stayed intact.
- **Continuation evidence.** [The readout edit](../training/model/copy_readout.py) copied 64 INT8 weights, reversed their sign, adjusted their scale for both temperatures and edited the finish bias. Each branch reads its own hidden features. The resulting finish logit equals the original finish logit minus a fraction of the continuation logit. The original continuation output remains available. On 64 checks per export the maximum finish-score error against that formula was below 0.0000001.
- **Larger encoder.** [The Base experiment](../training/model/base_edit.py) scaled the encoder update relative to its own starting weights by 0.75, 0.875 and 1.125. It kept the trained pooling and heads fixed. None cleared 0.97 English AUROC. This experiment covers English and Hindi only. The other 21 languages were unavailable.

## Node.js latency

One Apple M2, Node v24.14.0, one inference thread per worker, warmed up, 128 paired validation windows. Graph order rotated between windows. Wall time includes sending eight seconds of PCM, feature extraction, inference, policy and receiving the result. Voice detection, recognition, response generation, synthesis and playback are outside this measurement.

| Graph | Worker median | Node median | Node p95 |
| --- | ---: | ---: | ---: |
| Smart Turn v3.2 | 45.06 ms | 46.49 ms | 48.91 ms |
| Pause | 19.73 ms | 21.19 ms | 22.23 ms |
| Pause with signed copy | 19.73 ms | 21.13 ms | 22.51 ms |
| Narrow | 17.33 ms | 18.77 ms | 19.56 ms |

Narrow reduced median request time by 11.4% relative to Pause. The same request took 2.48 times as long with Smart Turn. These measurements support a local CPU comparison only.

On all 6,533 labelled call validation pauses, using the local benchmark grid with a 300 ms mean wait budget, INT8 Pause cut in 60.83% of the time and Narrow 60.74%. At a 5% cut-in limit the waits were 2,233 and 2,237 ms. At unchanged settings, actions or deadlines differed on 980 pauses. The speed candidate passed the proposed 25 ms median and pooled and per-domain regression limits. It needs a separate pilot because of these decision changes.

## Repeated-read confirmation

[Record reads](../training/model/record_reads.py) recomputed the actual INT8 outputs with batch size one. The [selection code](../training/model/repeated.py) tried 999 settings per model for each of five weight choices on 3,181 clean pauses from 12 conversations. It minimized mean delay with equal weight per domain and no more cut-ins than Smart Turn in **each** domain. Reads occurred at 200, 500, 800 and 1,200 ms while still silent. A timer that fired before or at a new read stayed final. Resumed speech canceled pending replies. Missed turn endings cost 1,500 ms.

We froze the choices before scoring 850 separate validation pauses from 17 conversations. This group was reserved for this selection exercise and may have appeared in earlier research. No test set was opened. The table reports simulated time after speech ends, excluding compute. Each row has 631 mid-turn pauses and 219 endings.

| Policy | Cut-ins ↓ | Mean delay ↓ | Endings by 500 ms ↑ |
| --- | ---: | ---: | ---: |
| Smart Turn, single read | 286 | 794 ms | 119 |
| Full, original | 158 | 1,131 ms | 38 |
| Full, settings only | 177 | 943 ms | 17 |
| Full, signed copy × 0.25 and settings | 176 | 947 ms | 21 |
| Fast / Pause, original | 171 | 1,141 ms | 44 |
| Fast / Pause, settings only | 179 | 1,082 ms | 62 |
| Fast / Pause, signed copy × 0.5 and settings | 183 | 1,018 ms | 71 |

The Fast copy saved 64 ms against settings alone but added four cut-ins. Paired 95% intervals from resampling conversations were 43–86 ms saved and −0.15 to +1.31 percentage points in cut-ins. The exported Pause copy reproduced all 850 simulated deadlines. Full's copy added 4 ms. Neither met the rule requiring faster replies and no extra cut-ins versus settings alone. The settings-only choices passed the comparison with Smart Turn on cut-ins and with the original on delay, but both cut in more often than the original. Full also handed off fewer endings within 500 ms.

The held-out task domain was especially difficult. Leaving it out of selection produced 236 Fast cut-ins against 170 for Smart Turn. Retaining the historical 30 ms eligibility margin changed Fast copy cut-ins from 183 to 182 on confirmation. A simulated 2,000 ms continuation hold reduced original Fast cut-ins to 162 but raised mean delay to 1,240 ms. The runtime still defaults to 1,500 ms for timed repeated reads. Pipecat retains its own one-read settings.

### Narrow on repeated reads

A separate diagnostic replay used the same 850 pauses with the original Fast policy. Narrow changed 124 timers. Cut-ins fell from 171 to 160 of 631 (27.1% to 25.4%). Mean delay moved from 1,141 to 1,140 ms. The paired 95% intervals were −3.20 to −0.61 percentage points in cut-ins and −22 to +19 ms in mean delay. Only 38 endings reached the agent by 500 ms versus 44 with Pause, and 11 endings were missed versus 10. This retrospective check shares recordings with the other comparisons. Confirm the result on fresh conversations before changing playback.

### Local files

For the [Node client](../js/cuewise.mjs) use the Full graph as `model` and set `pauseModel` to the desired graph. The original graph and policy are the rollback. Only use the new files on repeated-read hosts.

| Purpose | Local path |
| --- | --- |
| Original Pause | `runs/endpoint-v08/cuewise-pause.int8.onnx` |
| Narrow shadow pilot | `runs/repeated-v08/narrow1024/pause.int8.onnx` |
| Raw narrower checkpoint | `runs/repeated-v08/narrow1024/narrow.pt` |
| Signed copy experiment | `runs/repeated-v08/selected/pause-copy.onnx` |
| Settings only, original Pause or Fast | `runs/repeated-v08/selected/pause.toml` as `pausePolicy`, threshold 0.5736 and slope 0 |
| Settings only, original Full | `runs/repeated-v08/selected/full.toml` as `policy`, threshold 0.8877 and slope 2.2974 |

### Reproduce with the local weights and recordings

Run from the repository root after the original Base comparison. Use a fresh output path for each experiment. The second command freezes the repeated-read settings. The scripts refuse stale scores.

```bash
source .venv-train/bin/activate
export PYTHONPATH=training:python
out=$(mktemp -d runs/check-v08-XXXXXX)
python -m model.record_reads --out "$out"
python -m model.repeated --out "$out"
python -m model.record_reads --out "$out" --confirm
python -m model.repeated --out "$out" --confirm
python -m model.package_repeated "$out"
python eval/check_repeated.py "$out"
python -m model.narrow --out "$out/narrow1024"
python eval/compare_pause.py "$out/narrow1024" --limit 64
python eval/compare_pause.py "$out/narrow1024"
python eval/check_repeated.py "$out" --narrow
python -m model.base_edit --out "$out/base-edit" --device mps
PAUSE_MODEL="$out/narrow1024/pause.int8.onnx" node --test js/cuewise.test.mjs
python eval/node_windows.py | node js/latency.mjs runs/endpoint-v08/cuewise-pause.int8.onnx \
    "$out/narrow1024/pause.int8.onnx" "$out/selected/pause-copy.onnx" "$HOME/.cache/cuewise/smart-turn-v3.2.onnx"
```
