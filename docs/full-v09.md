# Cuewise Full v0.9.1 candidate

13 December 2026 · Historical candidate · See the [14 December update](full-v092.md) for the current evaluation.

**Use one eight-second ONNX graph for all ten audio outputs.** The v0.9.1 file is `runs/full-v09/voice/cuewise-full.onnx` (10,239,404 bytes). The [Node.js client](../js/voice.mjs) keeps one worker warm and creates separate state for each caller. The [measurement record](full-v09.json) stores the latest file hash under `voice.package`. The earlier v0.9 model remains in `runs/full-v09/candidate` for comparison. The original v0.8 files remain available for rollback.

## Short audio, echo and interruptions

The earlier noise projection missed most added noise when left padding occupied much of the model input. We fitted 320 noise weights and a bias on 2,880 variants of 720 local training windows. When the first ten frames have constant spectra, the graph combines the new projection with the original neural noise score at a 75/25 logit ratio. Otherwise it keeps v0.9's noise calculation. The second change checks for near-exact copies of playback at 41 delays from 0 to 400 ms. A direct match must cover both the last 600 ms and the latest 100 ms at the same delay. The graph sets echo to one on a match and keeps the learned echo probability otherwise.

**Local validation.** The noise comparison used 86 pauses across 43 conversations with paired unmodified and artificially noisy versions at 0–15 dB SNR. The windows of different lengths came from the same pauses.

| Added noise detected | Full v0.9 | Full v0.9.1 |
| --- | ---: | ---: |
| Last 1 second | 4/86 | 84/86 |
| Last 3 seconds | 11/86 | 86/86 |
| Up to 8 seconds | 86/86 | 86/86 |

Neither model flagged any of the 86 original windows at each length. Across 2,252 paired comparisons the changes left the turn, continuation, interruption, acknowledgment, phone, rate, sentence and winning language outputs unchanged. The timing results below are from the v0.9 replay. The latest graph preserves its turn computation and timing settings.

The first direct playback rule raised double-talk errors from 3 to 4 of 178. A stricter rule restored 3/178. On 640 additional validation examples from the same 12 sessions, both versions caught 203/222 simulated room echoes and mislabeled 5/211 overlapping callers as echo. This exceeds the proposed 1% limit. In 73 overlap events excluded by onset from the earlier screens, a threshold of 0.425 caught more interruptions but raised false stops at 300 ms with simulated echo from 4/45 to 13/45. The client retains 0.5. At 500 ms that caught 19/28 interruptions and stopped on 2/45 acknowledgments in that condition.

**ElevenLabs diagnostic.** Two stock voices read 12 invented phrases each in English and Hindi. Only the text was submitted for synthesis. The audio stayed outside training and the bundle. The first run revealed both failures, so the rerun is a regression check. Script labels are approximate, especially for deliberately unfinished phrases. Reusing the clips across delays does not add speakers.

| Scripted check | Full v0.9 | Full v0.9.1 |
| --- | ---: | ---: |
| Added noise detected at 5 dB SNR | 0/16 | 16/16 |
| Clean clips flagged as noisy | 0/16 | 0/16 |
| Playback alone stopped the agent | 12/24 | 0/24 |
| Deliberate interruptions caught | 24/24 | 24/24 |
| Acknowledgments stopped the agent | 2/24 | 2/24 |

Direct playback was delayed 40, 120 or 260 ms and attenuated by 15 dB. These delays align to the 10 ms frame grid. Real playback can drift, distort and reflect. The new check should be tested with actual speakerphone recordings. At 200 ms and a 0.5 threshold, both Full models got 7/8 English and 4/8 Hindi turn labels right, versus 5/8 and 4/8 for Smart Turn. Full identified the language on 8/8 English and 4/8 Hindi clips. It scheduled a reply before the timeout on three of four partial Hindi utterances. Keep automatic routing off.

**Latest Node measurements.** In 128 paired requests on an Apple M2 with four inference threads, Full v0.9.1 took 22.49 ms median and 26.79 ms p95. Smart Turn took 21.80 and 23.06 ms. Full with playback took 22.81 and 25.83 ms. In a separate burst test, one shared worker processed simultaneous pause requests from one, four and eight callers with p95s of 25.10, 79.15 and 187.26 ms. A single worker queues those requests. Measure the first audible response on the actual stack before choosing the worker count.

## Earlier v0.9 weight changes

1. **Turn and continuation.** The original Full readouts won the transfer screen. We fitted alternatives on 2,400 training pauses using finish, continuation, sentence completion and a copied Smart Turn classifier. The task-oriented domain lost too much discrimination. Neither proposed change passed. The new model retains the v0.8 turn scores. The new repeated-read timing policy is responsible for the change in when it replies.
2. **Interruption and backchannel.** The donor trained with simulated echoes shared all 87 tensors outside the floor classifier with Full, bit for bit. We used 75% donor and 25% original weights on its eight tensors, then quantized the linear layers per output channel. The separate echo detector stayed fixed.
3. **Phone line and noise.** Four hundred training windows provided 1,600 clean, noisy and simulated phone examples. We fitted linear projections on mean, standard deviation, maximum and minimum energy in each of 80 log-mel bands. The new phone score uses the spectral classifier. Noise combines 75% new and 25% original logits. Both run inside the same graph.
4. **Other skills.** Across 2,368 paired evaluation windows, the maximum absolute change in finish, continuation, sentence completion, echo, speaking rate and winning language probability was zero. The winning language was identical throughout. The model retains all 23 language outputs.

The [telephony](https://huggingface.co/matthiastl/smart-turn-telephony) and [interview](https://huggingface.co/pikaia-ai/smart-turn-v3.2-interview) fine-tunes paired with 79 Smart Turn tensors. Trying their readouts with Full's features gave no consistent gain. The [Indic](https://huggingface.co/adimyth/indic-smart-turn) mapping was ambiguous. The [backchannel](https://huggingface.co/pipecat-ai/backchannel-detector) and [voice reader](https://huggingface.co/pipecat-ai/voice-reader) models had incompatible shapes. This iteration added no weights from these five outside models. Only the local model files were inspected.

## Turn accuracy and timing

We used validation conversations excluded from training and from the initial three-domain timer fit. Those calls may have appeared in earlier research. Each replay sampled 50 pauses by ID hash from each of 26 conversations. The second replay used the next 50 in each conversation, with no repeated pause IDs. These are related samples. Both include only clean pauses longer than 200 ms.

**First replay.** At a common 0.5 threshold, Full reached 77.2% turn accuracy and Smart Turn reached 60.4%. At a 600 ms average wait budget, the local benchmark grid found 35.4% cut-ins for Full and 46.9% for Smart Turn. The first timer we tried on Full was too slow. It averaged 1,034 ms against 740 ms for Smart Turn. We kept this result and started a separate follow-up.

**Follow-up.** We chose the timer on the three development domains and the earlier 17-conversation sample. We capped the development mean at 710 ms per domain and protected the share handed off by 500 ms within five percentage points of Smart Turn. Then we measured the frozen settings on 1,300 different pauses from the same 26 conversations. The model was run directly on each eligible read.

| Follow-up replay | Cut-ins / 999 | Mean decision | By 500 ms / 301 | Missed endings | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smart Turn v3.2 | 431 | 861 ms | 148 | 14 | 1,500 ms |
| Fixed 800 ms | 377 | 805 ms | 0 | 2 | 800 ms |
| Fixed 655 ms, matched to Full | 486 | 661 ms | 0 | 2 | 655 ms |
| Full with v0.8 timer | 201 | 1,092 ms | 58 | 18 | 1,500 ms |
| Full with packaged timer | 323 | 660 ms | 163 | 5 | 1,500 ms |

**14 December audit.** The first and second 26-conversation samples shared all 42 speaker IDs. They had no repeated pause IDs. The second sample is exploratory because we changed the timing strategy after the first replay. On the separate 17-conversation development set, Smart Turn cut in 286/631 times at 793.607 ms mean, a fixed 800 ms timer cut in 263 times at 809.589 ms, and a fixed 784 ms timer cut in 283 times at 793.808 ms. Full cut in 240 times at 679.694 ms. This set contributed to choosing the timer.

The fixed timer fires only if the caller has not resumed. Missed endings cost 1,500 ms for every method. The 655 ms and 784 ms comparators minimize absolute mean delay difference from their respective references on the same sample. No cut-in labels inform that choice. The fixed 800 ms comparator is specified independently. On the follow-up, Full cut in 54 fewer times than the 800 ms timer and averaged 144 ms less delay, with three extra missed endings. All figures exclude inference and audio generation. See the [three-replay comparison](timer-audit.json).

Compared with Smart Turn, the packaged setting produced **25.1% fewer cut-ins and 201 ms lower mean decision delay** here. Paired 95% intervals from resampling conversations were 6.1–15.9 percentage points fewer cut-ins and 133–268 ms less delay. Compared with the old Full timer, there were 122 additional cut-ins and a 431 ms reduction in mean wait. The task-oriented development set remains a problem. Full cut in 220 times there against 170 for Smart Turn.

Smart Turn reads once at 200 ms with its 0.5 rule. Full reads at 200, 500, 800 and 1,200 ms, replacing only outstanding timers. Both have a 1,500 ms ceiling. The packaged threshold is 0.81, silence slope 3.0 and continuation hold threshold 0.5. A missed turn ending costs 1,500 ms. The simulation excludes inference and downstream audio. The local single-read grid also favored Full at a 600 ms budget on the follow-up sample (34.0% against 50.0%). These results describe the tested workloads. They do not establish a public ranking or a live Pipecat result.

## Skill checks

The paired checks used different examples from the selection screen. Some came from the same conversations. Codec and noise tests used one Open Yap conversation with 160 paired examples per condition. The noise test used added noise at 0–15 dB SNR.

| Skill | Original Full | Candidate |
| --- | ---: | ---: |
| G.723 narrowband versus original, accuracy | 87.5% | 99.7% |
| Narrowband Opus versus original, accuracy | 84.7% | 97.8% |
| Added noise versus original, accuracy | 93.1% | 99.7% |
| English / Hindi sentence completion, accuracy | 96.4% / 96.4% | unchanged |
| English / Hindi clip language recall | 98.4% / 90.1% | unchanged |
| Speaking-rate mean absolute error | 0.38 syllables/s | unchanged |
| Simulated echo recall | 87.6% | unchanged |

The Hindi clip set is synthetic. Earlier recorded-call Hindi recall was only 20.2%. Leave automatic language routing off pending real Hindi and Hinglish checks. One of 121 simulated double-talk examples was classified as echo. Verify recorded speakerphone audio and genuine narrowband carriers before production use.

**Interruption tradeoff.** The same 143 interruptions and 241 acknowledgments were replayed clean and with simulated playback echo. These counts include the echo veto. We use a 0.5 interruption threshold in the Node client. The original Python runtime used 0.7 and caught only 48/143 clean interruptions at that setting. On 14 December we changed both clients to read the file recommendation of 0.5. An explicit override still wins. The fallback for files without a recommendation is 0.7.

| Condition and model | Interruptions caught ↑ | Acknowledgments that stopped playback ↓ |
| --- | ---: | ---: |
| Clean, original at 0.5 | 93 | 16 |
| Clean, candidate at 0.5 | 81 | 9 |
| Mixed, original at 0.5 | 105 | 91 |
| Mixed, candidate at 0.5 | 62 | 17 |

Fewer unnecessary stops come with more missed interruptions. Check real double-talk before allowing automatic playback control. This is the most important outstanding weight issue.

## Earlier v0.9 compute and integration

On an Apple M2 using Node v24.14.0, four CPU inference threads, one warmed worker per model and 128 paired PCM16 windows, the packaged graph took **24.46 ms median and 33.91 ms p95**. With an extra playback buffer those times were 25.93 and 33.41 ms. Smart Turn took 25.26 and 33.43 ms. Each timing includes sending audio to the Python process, inference, policy and receipt of the result. Playback traffic used a different buffer for timing only. This benchmark measures a single request at a time. Measure concurrency and time to first audible response separately.

[Integration instructions](../README.md) cover one model per worker, independent call state and the timer contract. Provider suggestions, cancellable drafts and masking use host transcript data. Draft reuse needs confirmed final text. No learned request-stability head or automatic coverage of spoken personal information is claimed.

## Reproduction

From the repository root, use the existing local datasets and pinned model files. The build scripts use a fresh `runs/full-v09` directory in a clean checkout. Preserve the earlier study's `runs/repeated-v08` scores and the original Full export. The scripts reject mismatched inputs and existing result files. If old scores are missing, reproduce the [v0.8 reads](repeated-v08.md) first.

```bash
source .venv-train/bin/activate
export PYTHONPATH=training:python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m model.full_records
python -m model.full_skills
python -m model.channel_fit
python -m model.full_fit
python -m model.full_donors
python -m model.full_policy
python -m model.full_build
python eval/full_turns.py
python eval/full_skills.py
python -m model.full_timing
python eval/full_turns.py --followup
python -m model.full_package
python -m model.short_noise
python -m model.short_build --pilot
python eval/short_audio.py --pilot
python -m model.short_build
python eval/short_audio.py
node --test js/voice.test.mjs
python eval/node_windows.py | node js/full-latency.mjs
python eval/node_windows.py | node js/full-concurrency.mjs
```

The optional speech diagnostic uses local WAV files from `runs/full-v09/voice-check/elevenlabs`. Run `python eval/voice_check.py` followed by `python eval/voice_check.py --short` for a fresh pair of reports. Generating new audio with `python eval/synthetic_voice.py elevenlabs` uses account credits and can produce different audio. The measurement record contains the WAV hashes. The scorer uses no network.
