# Cuewise Full v0.9.6 · A second interruption decision

16 December 2026 · Experimental · [Measurement record](full-v096.json) · [Prior transfer](full-v095.md)

**Result.** With synthetic agent playback and identical decisions at 500 and 800 ms, the new graph detected 64 of 121 labeled interruptions, up from 46. False stops fell from 65 to 58 out of 310 acknowledgments. It passed the predeclared count checks. It still missed 57 interruptions and stopped on 18.7% of acknowledgments. Keep automatic cancellation off. The project default remains [v0.9.4](full-v094.md).

## What the weights do

The first read remains v0.9.4. An optional second read can recover speech that continues beyond a short acknowledgment. The graph contains the [Pipecat backchannel detector](https://huggingface.co/pipecat-ai/backchannel-detector/tree/4896f4774cdf1a9c5b581b0cd4a0c4000e8bb854) front end, convolution layers, recurrent layers, intent classifier and auxiliary speech projection. The single file retains the eight-second context, original eleven outputs and the original streaming VAD weights. It is 14,315,745 bytes. No gradient training or extra model service was used.

Only a host declaring an 800 ms overlap during playback supplies the filtered microphone tail. The runtime estimates a delay from recent mic and playback audio, attenuates matching playback bands, and pads the most recent 800 ms with 200 ms of leading zeros. A fixed agent state and zero initial recurrent state make this a one-second donor calculation. The donor branch has no access to subsequent samples. The main encoder still receives the unfiltered signals. The original playback and history checks and echo veto apply. Raw ONNX hosts that omit the optional waveform keep the parent decision.

The new correction adds a two-weight projection to the interruption logit before the original softmax. It can change interruption and acknowledgment probabilities. It leaves the old echo score, policy thresholds and other outputs intact.

- The intent feature is the log odds of the highest combined probability of a negative response or taking the floor in the last 400 ms.
- The speech feature is the log odds of the donor's mean speech probability in the last 160 ms.
- The additive correction is `2.0 × intent + 0.4 × speech − 4.55`. The probabilities are clipped to the interval from 0.00001 to 0.99999 before conversion to log odds.

Selection used previous development recordings exclusively. In each of three groups, we required no fewer cumulative catches and no more cumulative false stops under both playback sources. We also included 400 agent-only controls. A fixed grid prioritized improvement in the weaker playback condition, then the number of false stops avoided. The frozen candidate gained 49 detections on synthetic and 21 on partner playback across the development groups. The candidate was written before scoring the new calls.

## New evaluation calls

The [DataHive English sample](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample) provides two synchronized channels. Starting with 36 recordings, we retained the first call per pair in filename order only when neither anonymous speaker ID had appeared earlier in the selection. This yielded 31 conversations, 62 IDs and 3 hours 59 minutes of source audio. The sample was new to this Cuewise development series. We cannot establish whether individuals appear in other corpora. See [NOTICE](../NOTICE) for attribution.

We resampled to 16 kHz and used the existing two-channel speech timing rules, including bleed suppression, to derive overlap labels. Labels reflect whether a speaker went on to take the floor. No one independently adjudicated intent. Each conversation contributed up to 40 events selected by an event ID hash. Exactly 431 onsets had the required history and observation window. Each was scored under two conditions. The counts share callers and must not be pooled.

1. **Synthetic playback.** An unrelated prerecorded English or Hindi phrase was played into a simulated acoustic path and mixed with the caller. The speaker timing labels come from English conversations. This condition is a proxy for an agent talking independently of the human speaker.
2. **Partner playback.** The other person's synchronized track supplied the reference. A human partner can yield the floor, which is itself related to the timing label.

For both reads the same mixed waveform was cut at the corresponding instant. In the simulation the gain and room response are chosen for the whole clip. The runtime sees only the prefix ending at each decision. Each method was evaluated at known onset times. The comparison therefore measures the classifier given a timestamp. It does not establish live end-to-end recall. No agent microphone recordings, transcripts, test split or additional paid synthesis were used.

### Results on the same events

Each cell gives interruptions caught out of 121, followed by mistaken stops out of 310. The last two rows use the union of both decisions. An event that already stopped playback at 500 ms is counted only once.

| Schedule and model | Synthetic catches / mistakes | Partner catches / mistakes |
| --- | ---: | ---: |
| 500 ms · v0.9.4 and v0.9.6 | 29 / 41 | 57 / 18 |
| 500 ms · first v0.9.5 transfer | 46 / 38 | 60 / 18 |
| 800 ms only · v0.9.4 | 34 / 38 | 63 / 9 |
| 800 ms only · v0.9.6 | 60 / 23 | 72 / 8 |
| Both reads · v0.9.4 | 46 / 65 | 76 / 26 |
| Both reads · v0.9.6 | **64 / 58** | **79 / 21** |

The second read added 35 catches and 17 false stops to the candidate's own 500 ms decision under synthetic playback. Comparing both models on the same schedule isolates the net gain of 18 catches and seven fewer false stops. The 800 ms read alone made fewer mistakes but postpones possible decisions. The best scheduling policy still needs live evaluation.

We paired decisions by event and resampled whole conversations 10,000 times. These descriptive 95% percentile intervals cover variation among calls, without accounting for systematic label error or dependence on the two synthetic voices.

| Change in percentage points versus v0.9.4, both reads | Estimate | 95% interval |
| --- | ---: | ---: |
| Synthetic interruption recall | +14.88 | +6.90 to +21.13 |
| Synthetic false stop rate | −2.26 | −5.18 to +0.94 |
| Partner interruption recall | +2.48 | −4.08 to +7.90 |
| Partner false stop rate | −1.61 | −3.35 to −0.37 |

Individual errors still moved in both directions. In synthetic playback, 22 misses were recovered and four prior catches were lost. We prevented 13 false stops and introduced six. During partner playback we recovered eight and lost five catches, prevented six false stops and introduced one.

### Echo and streaming activity

Of 372 candidate room controls, 297 met the audible-echo criterion. We forced both reads despite having no actual caller onset. Across those 297 cases, playback stopped three times with v0.9.4 and twice with v0.9.6. The echo score was unchanged. It recognized 234 at the late read, or 78.8%, below the 80% target. Echo was also flagged on 74/431 synthetic and 56/431 partner overlap windows. An acknowledgment may already have ended by the late read. These are overlap-window counts, not independently labeled echo errors.

We also tried a separate optional runtime guard. It permits a playback correlation of 0.78 and a residual power share of 0.40, in place of 0.985 and 0.04, with the same small power allowance for noise. The default remains unchanged. We replayed 32 ms packets beginning 1.28 seconds before the labeled onset, using up to ten onsets per conversation and all room controls. The two-read results above do not rely on this heuristic.

| Streaming check | Default | Optional room guard |
| --- | ---: | ---: |
| Synthetic windows with a new speech start in the first 500 ms / 238 | 14 | 117 |
| Partner windows with a new speech start in the first 500 ms / 238 | 5 | 149 |
| Playback-only windows active at the reference instant or with a new start over the next 800 ms / 297 | 213 | 146 |
| Playback-only windows with a new start in those 800 ms / 297 | 108 | 113 |

The detector often already reported speech at caller onset because it heard the agent. A transition after onset is only a timing proxy. The optional guard reduced the number of playback-only windows with any activity but increased the number containing a new start. Neither mode gives reliable caller-onset timestamps by itself. A speech start must never be used as the sole interruption rule.

### English and Hindi smoke tests

A separate check used two prerecorded synthetic voices, repeated phrases and three playback levels. In 24 examples per row the two-read English interruption count rose from 13 to 15 and Hindi from 11 to 17. Mistaken stops on acknowledgments stayed at one for English and four for Hindi. Playback-only stops stayed at zero and three respectively. These repeated clips do not demonstrate generalization to Hindi or Hinglish callers.

## Node latency

One persistent worker per model, four CPU threads on the Apple M2, three warmups and 128 paired eight-second inputs. Request order alternates, with the first worker reversed for the second pass. Times include PCM transport, features, inference and policy. They exclude queueing under load, collecting the speech evidence and producing a spoken reply. Each cell gives median / 95th percentile in milliseconds.

| Workload | Run 1, Full | Run 1, reference | Run 2, Full | Run 2, reference |
| --- | ---: | ---: | ---: | ---: |
| All eleven scores, no playback · Smart Turn reference | 20.68 / 25.51 | 21.04 / 23.87 | 21.96 / 25.81 | 21.28 / 26.41 |
| Pause without unused echo diagnostic · Smart Turn reference | 20.61 / 24.51 | 20.82 / 25.79 | 20.83 / 25.35 | 21.92 / 26.71 |
| Active 800 ms read · v0.9.4 reference | 25.55 / 28.46 | 22.77 / 25.45 | 28.29 / 41.37 | 25.32 / 34.42 |

The all-score comparison split across runs, with 129 wins in 256 paired requests. There is no reliable lead over Smart Turn. The active donor adds about 2.8–3.0 ms at the median. That workload mixes delayed playback for timing and checks the unaffected client outputs on the same buffers.

## Reproduction

Use a separate run directory in a clean research checkout with the earlier study artifacts available. The local scripts expect `runs/full-v096` to be absent before setup. The runtime bundle contains the single model and client code only. Model inputs and measurements are pinned by hash. The first run downloads the public source tracks and stores the resampled channels under the ignored training data directory.

```bash
source .venv-train/bin/activate
export PYTHONPATH=training:python:eval OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python - <<'PY'
import json
from pathlib import Path
record=json.loads(Path('docs/full-v096.json').read_text())
root=Path('runs/full-v096')
root.mkdir()
for k in ('plan','freeze'):
    (root/(k+'.json')).write_text(record[k+'_text'])
PY
python eval/fresh_duplex.py
python eval/late_dev.py
python -m model.late_select
python -m model.late_build
python eval/late_replay.py
python eval/late_scripts.py
for i in 0 1; do
  for mode in raw pause late; do
    python eval/node_windows.py | node js/late-pair.mjs "$mode" "$i" > "runs/full-v096/${mode}${i}.json"
  done
done
python -m pytest -q tests training/tests training/model/tests
node --test --test-concurrency=1 js/*.test.mjs
```

The report assembler, `eval/late_report.py`, verifies the replay inputs, decisions, code and benchmark provenance. It requires a fresh output path. Keep the published measurement file separate. The next milestone is live playback with independently labeled onset, intent and false stops per minute. Freeze the decisions before assessing new speakers.
