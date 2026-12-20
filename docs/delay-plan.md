# Shorter delays with weight-space edits

19 December 2026 · [Release sequence](roadmap.md#release-sequence) · [Release checks](v1-release-plan.md) · **Phase 1 in progress. Continuation hold off by default. No weight edit promoted.** Steps 6–8 below belong to later phases.

## Direct timing weight edit, 19 December

**Offline candidate only.** The [Full ONNX experiment](../runs/delay-plan/value/constrained/cuewise-full-early.onnx) adds four projections to the same eight-second room-filter graph. Each reads 384 pooled values, 64 finish states, finish probability and clipped log odds. There are 1,804 new fitted coefficients including biases. No continuation input, extra audio or second model is needed. The original 14 outputs and 48 language codes remain unchanged.

The [solver](../training/model/turn_value.py) works backwards from the last read. It estimates whether acting on this packet saves time given the cost of a premature reply and the actual result of later decisions on training audio. The unconstrained variant with a 1,000 ms cut-in cost, zero extra miss penalty and regularization 0.1 achieved 330 cut-ins but missed 199 endings. A separate test with 73 causal energy features still missed 211 endings at 321 cut-ins. Both failed. A bounded edit selected on development calls alone added two cut-ins when refitted by conversation fold. It also failed.

The [revised selection](../eval/turn_safe.py) rejects newly triggered cut-ins in five training folds, the nominal development replay and the continuous development replay. It rejects additional responses on unmatched VAD events. Each read screened 432 settings. The 360 training conversations and 12 development conversations all influenced selection. These checks cannot demonstrate generalization.

| Same adaptive VAD on 24 tracks | Valid mean ms | Mean including misses, ms | By 500 ms | Cut-ins | Misses | Unmatched replies |
|---|---:|---:|---:|---:|---:|---:|
| Single-read Smart Turn | 831.72 | 956.64 | 681 | 333 | 283 | 1,330 |
| Current Full default | 533.47 | 627.14 | 648 | 389 | 147 | 1,545 |
| Full with 480 ms second read | 527.45 | 619.79 | 709 | 386 | 144 | 1,550 |
| Full with the same read schedule and revised weights | 524.97 | 617.54 | 714 | 386 | 144 | 1,550 |

The revised weights advanced 58 valid decisions by 59 ms on average. They also advanced 17 existing premature replies by 49 ms on average and 129 existing unmatched replies. The other three changed deadlines expired after speech resumed. The 1,504 ms penalized p90 was unchanged. Timing excludes compute and downstream audio. **Do not deploy.** The small mean gain and unchanged counts hide earlier cut-ins, and the candidate still exceeds Smart Turn's cut-in count by 53. Test new evidence that distinguishes those ambiguous pauses before further calibration.

The [builder](../training/model/turn_credit_build.py) retained all original graph nodes and tensors. The [export check](../eval/turn_credit_check.py) reproduced the deadlines on 14,507 cached reads and ran both complete graphs from PCM on all 207 changed windows. All original outputs matched byte for byte there and on 24 separate mixed checks. The experimental output `early_reply_ms` supplies a possible advance for each of the four general-profile packets at 224, 480, 800 and 1,216 ms. The ordinary SDK ignores the added output. The full graph SHA-256 is `e7c2edd3b8f00870c7f9d51e9951a7bebf59a215dc25266fc03ade721868511d`.

Codex's last candidate before its usage limit, `runs/delay-plan/pair/cuewise-full-pair.onnx` (SHA-256 `f5676215…`), adjusts the 480 ms read. On the same adaptive replay, pooled cut-ins went from 386 to 385, misses from 144 to 143, replies within 500 ms from 709 to 719 and the mean wait from 619.8 to 618.1 ms. A replay of the built graph on 1,578 pause pairs changed 154 windows. 28 endings were answered sooner and 2 later. 10 existing cut-ins came sooner. On open_yap, one cut-in went away and one more ending was answered. **Not kept**, for the same reason as the edit above: the small mean gain hides earlier cut-ins. Records: `runs/delay-plan/pair/result.json` and `verified.json`.

For a fresh experiment use the verified step 0, pool and continuous replay caches with `PYTHONPATH=training:python:eval`. Run `python -m model.turn_value`, `python eval/turn_credit.py`, `python eval/turn_credit_folds.py`, `python eval/turn_safe.py`, `python -m model.turn_credit_build` and `python eval/turn_credit_check.py`. The local reports are under `runs/delay-plan/value` and its `constrained` subdirectory. The rejected history variant uses `python -m model.turn_history`, `python eval/turn_history.py` and `python eval/turn_history_fit.py`. Existing fit files are protected against overwriting.

## Current behavior

The default reply policy in Python, the Node worker and the microphone console ignores the continuation score. The explicit user decision to remove the hold changes timing independently of the weight experiments. Earlier comparisons below retain the old policy as their reference. The new behavior fails the old cut-in criterion and remains under evaluation. No release approval follows from this change.

The finish score still sets a deadline. Cancel it if speech resumes. A caller who resumes after playback begins needs interruption handling. A playback stop cannot undo a word already heard. No inference features were removed.

The historical control uses `max_hold_ms=1500` and `hold_threshold=0.5`. The new default uses `max_hold_ms=0`, including when silence is zero. Of the 195 actual timeouts the new rule advanced 165 and saved 463 ms on average across all 195. It recovered 32 missed endings and introduced 93 new cut-ins. The existing 1,500 ms safety timeout still applies to repeated reads. A universal 800 ms deadline would cut off at least 413 unfinished pauses even with a perfect earlier decision. The prior policy cut off 397.

### Continuous audio with the current Full preview

**Try the 480 ms second check in the repeated-read console** by setting **When to reply › Ask the model at these silences** to 200, 480, 800, 1200. The first check still runs at 224 ms. Only the second check changes, from the packet arriving at 512 ms to the one arriving at 480 ms. The 1,500 ms safety limit stays in place. This option is separate from the one-read Pipecat integration.

The [continuous replay](../eval/turn_finish_vad.py) used the same 24 caller tracks from 12 development conversations for every variant. The adaptive detector saw 5,077 pauses eligible for the first read. We matched 2,840 of 3,181 labels one-to-one to detections within 250 ms. The historical decision matched the earlier capture on every eligible pause. See the [per-set results and hashes](turn-timing-development.json).

| Policy | Mean ms | Valid replies only, mean ms | By 500 ms | Cut-ins | Missed endings | Replies without a matching label |
|---|---:|---:|---:|---:|---:|---:|
| Historical hold | 702.3 | 588.0 | 642 | 336 | 190 | 1,464 |
| Default without hold | 627.1 | 533.5 | 648 | 389 | 147 | 1,545 |
| **480 ms second check, no hold** | **619.8** | **527.5** | **709** | **386** | **144** | **1,550** |
| 800 ms limit, no hold | 586.7 | 501.8 | 648 | 470 | 129 | 1,591 |
| Already due deadline first | 627.0 | 533.3 | 648 | 390 | 147 | 1,545 |
| Finish correction | 543.9 | 458.8 | 785 | 477 | 124 | 1,683 |
| Smart Turn, one read | 956.6 | 831.7 | 681 | 333 | 283 | 1,330 |
| Fixed 800 ms timer | 915.5 | 832.2 | 0 | 343 | 189 | 1,331 |
| Timer matched to current mean per set | 628.5 | 554.3 | 280 | 656 | 119 | 1,605 |

Mean and p90 include a 1,504 ms penalty for each missed ending, including unmatched endpoints. The second mean uses only decisions after a labelled ending and before the caller resumed. The timer matched to the current mean used 448, 544 and 544 ms. Smart Turn took the first read at 224 ms with a 0.5 threshold and the same safety limit. All results exclude inference time, transport, provider response and playback. A decision counts as a cut-in when it lands before a labelled unfinished pause ends.

The earlier check improved mean wait in all 12 calls. A paired bootstrap by conversation gives a descriptive 95% interval of 5.9–9.4 ms saved. Decisions within 500 ms increased by 24 on Perit, 31 on task calls and six on Open Yap. Cut-ins changed by zero, −1 and −2 respectively. Both schedules reached 1,504 ms on 25 valid replies and the penalized p90 stayed at 1,504 ms. This small timing gain does not fix the long tail.

**Keep the earlier check optional.** It still made 50 more cut-ins than the historical policy and 53 more than one-read Smart Turn. Among unlabelled detections, the earlier schedule started 14 replies and avoided nine. Review these 23 cases separately before changing the default. A missing label alone cannot establish a noise trigger. The two schedules used exactly the same detector events.

### Where the additional cut-ins occurred

The [audit](../eval/turn_cut_audit.py) found 12 additional premature decisions on Perit, 31 on task calls and 50 on a single Open Yap conversation. Of the 93, only four happened by 500 ms. Another 73 happened between 500 and 800 ms. The caller resumed within 100 ms of 39 decisions, within 200 ms of 57 and within 500 ms of 86. These are cumulative counts on the nominal clock. All 93 remain in the cut-in total.

The offline energy heuristic flagged 34 cases with overlapping sound, 31 with a partner sound during the pause and seven long pauses without a partner response. It flagged no ambiguity in 21. These categories need human review. They cannot establish whether a caller heard agent speech or identify background noise reliably. For the next timing check, measure how often resumed speech cancels pending output before the first audio packet. Do not add a fixed delay to cover these cases.

**Which cut-ins a caller would hear, 19 December.** A reply decision plays over the caller only if they are still silent when the host's first audio starts, L ms after the decision. Otherwise a host that cancels pending output on resumed speech plays nothing. The [check](../eval/turn_cut_words.py) uses the audit's nominal clock and reproduces its 93 cases exactly. Of the 93 added cut-ins, 54 would play at L = 100 ms, 36 at 200, 24 at 300, 7 at 500 and 1 at 800. Counting every cut-in, not only the added ones, pooled over the three sets:

| First audio after the decision | 0 ms | 100 ms | 200 ms | 300 ms | 500 ms | 800 ms |
|---|---:|---:|---:|---:|---:|---:|
| Historical hold | 397 | 352 | 303 | 251 | 202 | 144 |
| Default without hold | 490 | 416 | 355 | 290 | 226 | 159 |
| Smart Turn, one read | 414 | 346 | 297 | 245 | 177 | 119 |

Smart Turn's row replies at 200 ms when its first score is above 0.5 and at the 1,500 ms limit otherwise, as in `training/model/parent_reads.py`. It waits far longer on average, so these counts are not at matched delay. By set, Cuewise without the hold trails Smart Turn on task calls: 251 against 170 cut-ins, and 140 against 97 at L = 500 ms. The historical hold had 220 there. It also trails on Open Yap: 173 against 137, and 70 against 48. On Perit it is ahead: 66 against 107, and 16 against 32.

**What the Open Yap cut-ins were.** The Open Yap development set is one conversation, a quiz between two friends, so all 50 of its added cut-ins come from it. Its automatic transcript has word times; Perit and the task calls have none on disk. Each case was read from the words before the pause, the partner's words inside it and the words after. 15 cut the speaker off mid-clause, for example after "what is commonly known as a". 34 came after a finished sentence, often a quiz question the partner answered inside the pause. The label still calls these unfinished because the same speaker talked next. One is unclear. The transcript's own punctuation agrees with this reading on all 48 cases that both call clear. Of the 15 mid-clause cut-ins, 6 would play at L = 200 ms, 3 at 300 and 1 at 500. A first reading counted 16, 31 and 3. Its word split dropped a sentence's last word when the transcript stretched that word into the pause, and three labels changed once that was fixed. This is one conversation, read from an automatic transcript, not a listening test. Labels: `runs/delay-plan/finish/cut-review.json`; timings and words: `cut-words.json`.

**Every Open Yap cut-in, sorted by its words, 19 December.** The [sorter](../eval/turn_cut_real.py) applies one rule to every cut-in of each policy. A word belongs to the side of the pause where its midpoint falls. A cut-in is mid-clause when the last word before the pause has no full stop, question mark or exclamation mark. It has no words when the transcript's last word ends more than 1 s before the pause. Times are on the nominal clock.

| Open Yap | Cut-ins | After a finished sentence | Mid-clause | No words | Mid-clause still playing at L = 200 / 300 / 500 ms |
|---|---:|---:|---:|---:|---:|
| Historical hold | 123 | 95 | 18 | 10 | 11 / 7 / 6 |
| Default without hold | 173 | 129 | 33 | 11 | 18 / 12 / 10 |
| Smart Turn, one read | 137 | 99 | 26 | 12 | 15 / 8 / 6 |

Under every policy, four in five cut-ins with words follow a finished sentence. Removing the hold added 15 mid-clause stops, the same 15 as the reading above. Without the hold, Cuewise stops a speaker mid-clause 33 times against Smart Turn's 26, and 12 against 8 at L = 300 ms, while Smart Turn waits far longer on average. The partner energy groups do not find these stops: the default's 33 fall in every group, 13 with partner sound in the pause, 9 with crosstalk, 6 in long unanswered pauses and 5 clean.

**The model's reads already tell the two apart.** Over the labelled Open Yap pauses still silent when each read is taken, `end_of_turn` ranks finished sentences above mid-clause stops with AUROC 0.75 at the 200 ms read (209 pauses, 44 mid-clause), 0.79 at 500 ms (154) and 0.91 at 800 ms (107). `sentence_complete` gives 0.73, 0.79 and 0.89. Smart Turn's score gives 0.65 at its 200 ms read. With one conversation, each figure is uncertain by roughly ±0.09. This suggests today's outputs already carry what a targeted wait would need. The labelled cut-in count cannot show such a gain, because it charges a reply after a finished sentence the same as a mid-clause stop.

**What this means for the Phase 1 target.** On Open Yap, removing every one of the default's 33 mid-clause stops would still leave 140 counted cut-ins, above the historical 123 and Smart Turn's 137. That is because 129 of its cut-ins are replies after a finished sentence that the speaker happened to follow with more. The hold avoided 34 of those only by waiting after finished sentences, which also delays real turn ends. So on this set no finish edit can reach the historical cut-in count without bringing that wait back. This is a likely reason every finish alternative and steps 2 to 6 failed the gate. Task calls cannot be read yet, so it is unproven there.

**Perit and the task calls stay unread.** They have no transcript. Whisper base's configuration and tokenizer were downloaded on 19 December at revision `e37978b9` (4.37 MB, hashes in `training/data/outside/SHA256SUMS`). [Run on this Mac](../eval/turn_cut_transcribe.py) on the caller's own track, from 4 s before each pause to 2.5 s after it, its labels agree with Open Yap's reference on 61% of the pauses both read, against an 85% bar set before the run. Of its 81 disagreements, 45 end on the same word without a full stop or question mark, and 36 end on a different word. So the task-call gap to Smart Turn, 251 against 170 cut-ins, cannot yet be split into mid-clause stops and replies after finished sentences. Records: `cut-transcripts-*.json` and `cut-real.json`. The transcripts were written by a version of the script that also saved a start-time split (code `bf35086f`); only their words are read. Records from the earlier word splits are kept as `cut-real-start-split.json` and `cut-words-slack-split.json`.

## Progress

- **Step 0, 19 December.** The parent's turn and continuation scores are identical to the 13 December recording on all 10,110 reads, and Smart Turn's on all 3,181. So the measurements below describe the parent exactly. The parent's turn table is now the gate's: perit 54 / 504 cut-ins, 493 ms mean, 1,200 ms p90, 253 / 339 within 500 ms; otospeech_task 220 / 530, 627 ms, 1,500 ms, 461 / 694; open_yap 123 / 624, 680 ms, 1,500 ms, 279 / 490. Record: `runs/delay-plan/reads/parent-turns.json`.
- **Step 1, 19 December.** On pauses with no timing ambiguity, the parent's first-read AUROC is perit 0.94, otospeech_task 0.83 and open_yap 0.86, against 0.90, 0.70 and 0.77 on all pauses. Smart Turn moves from 0.70 to 0.81 on task calls. Of the 100 task-call pauses that both models get most confidently wrong:
  - 42 fall in ambiguous moments: 30 partner murmurs inside a held pause, 6 short acknowledgments counted as taking the floor, and 6 pauses nobody answered;
  - 40 have talk-over in the last half second, a count inflated because each speaker leaks into the other's track;
  - 18 are clean misses.

  The labels cap task calls only in part, so step 2 is judged on all three sets as planned. Record: `runs/delay-plan/reads/turn-errors.json`.
- **Step 2, 19 December: used up for turn timing.** Ridge readouts were solved in closed form on frozen-encoder summaries (the last frame, means over the last 0.24–4 s, the attention pool, and the finish and continuation heads' hidden layers). They used 22,849 windows from 360 training conversations, and the parent's own turn score was kept as an unshrunk input.
  - First read: the best pooled gain is +0.010, against the +0.020 bar, so the stop rule ends the step.
  - Later reads: gains of +0.019 to +0.022, with every set up.
  - Turn table, with the readout used only at the later reads and the parent's first read and hold kept: 91 more replies within 500 ms and 3–6 ms lower mean waits, but 7 more cut-ins (perit +2, otospeech_task +5).
  - Caution offset: none of 31 settings keeps every number level or better on all three sets. The readout moves along the parent's cut-in-versus-wait trade-off instead of beating it.

  Records: `runs/delay-plan/pool/fit.json`, `fit-pooled-reads.json`, `later-reads-table.json` and `later-reads-scan.json`.

- **Step 3, 19 December.** The spectrum experiment added 110 features from the last 3.2 seconds of existing log-mel input, including terminal energy slope, spectral tilt and the length of the last energy-active stretch. This last measure approximates voicing. Five conversation folds on 9,000 training pauses selected the ridge penalty. On 3,181 development pauses the first-read AUROC moved from 0.79723 for the step 2 pool and hidden layers to 0.79714. Task calls fell from 0.70035 to 0.69919. The gain missed the required +0.020 and one set regressed. **Reject.** No new inference operations shipped. The historical pool extractor changed after capture. All 3,181 first-read score pairs matched step 0, and 63 fresh encoder summaries matched the stored float16 vectors exactly. Reproduce with `python -m model.turn_prosody` then `python -m model.turn_compare` under `PYTHONPATH=training:python`. Local results are in `runs/delay-plan/prosody/result.json`.

- **Step 4, 19 December.** The [donor comparison](../training/model/turn_donor.py) used the last 1.28 seconds available at the first read. Each donor was reset per pause. turn-1-mini pooled states gave AUROC 0.79308 and a cropped Whisper Base encoder gave 0.79432, both below the step 2 value of 0.79723 on each set. Warm standalone CPU medians added 14.4 ms and 9.7 ms respectively, excluding shared feature extraction. Reject both variants. The results concern these specific crops and readouts.
- **Step 5, 19 December.** Using existing hidden states, fit two acoustic projections to estimate finishing and near-term resumption at the later reads. The training-selected rule added one cut-in on development calls. A separate screen of 238 settings selected a rule with 27 more replies by 500 ms and no added cut-ins on ideal read timestamps. This is a selection result on reused calls. It improved mean waiting by only 1.4 ms. The [candidate builder](../training/model/turn_release_build.py) folded the optional scores into a copy of the room-filter Full graph. The exported weights matched the numerical calculation within 0.0000001. All 14 existing outputs were bit-identical on 24 checks including batches.
- **Step 6, 19 December: meets its done-when on development data, with no margin.** The parent is the latest build, room-filter (`9063a1ce…`). On the 430 device scenarios it has 61 / 120 timely, 19 / 310 false and 9 / 120 mistimed stops, and a median stop of 683.2 ms. The 300 ms read runs the 500 ms path on only the last 300 ms of filtered audio, with a weight column of its own. A probe copy of the parent exposes the 1,179 overlap features. Through the live client, its events equal the parent's on 40 of 40 device trials, and the two-read replay of the capture gives exactly the latest record. Adding the 300 ms read to the clock leaves the parent's counts and median identical on all seven development sets.
  - Fit: closed-form ridge readouts on 4,194 300 ms reads from the training calls of floor_dense, open_yap_floor and otospeech_280h. One call in five was held out. This gave 61 directions × 24 cut points = 1,464 columns. The best column on the held training calls adds one false stop on device, synthetic, partner and dry, and one mistimed stop on partner.
  - Choice on the validation calls, as the plan says: exactly one of the 1,464 columns keeps every count on all seven sets. It is a ridge readout of GRU block 4 with cut 0.754. On device, timely, false and mistimed stay at 61 / 19 / 9, and the median falls from 683.2 to 647.1 ms.
  - Size of the gain: 3 of the 480 development takes stop 192 ms sooner, 2 on device and 1 on dry. The device mean falls only 6 ms, from 688.5 to 682.2. In 2,000 case resamples, the median falls in 44% and stays the same in the rest.
  - No margin: the nearest backchannel read is 0.003 below the cut, and the three takes are 0.006 to 0.017 above it. The column was chosen on these sets, so the counts flatter it.
  - **Not carried to step 8**, decided 19 December: three takes and no margin do not justify a third read. No graph was built and the runtime is unchanged.
  - Reproduce under `PYTHONPATH=training:python:eval`: `python -m model.early_read probe`, then `python eval/early_reads.py <sets> --reads 2` and `--reads 3`, then `python -m model.early_read fit` and `choose`. Records are in `runs/delay-plan/early/`: `fit.json`, `choice-all.json` and `choice-training.json`.
- **Noise reduction check, 19 December, outside the numbered steps.** The test used 144 development caller windows, each 8 s long and ending at the first read, with fan, hiss or motor noise added. DeepFilterNet3 removed more noise than the Full model's own filter: a median of 6.8 to 7.5 dB against 4.0 to 5.5 dB. It did not help turn evidence. On the noisy windows, AUROC stayed at 0.803, and correct calls at 0.5 fell from 100 to 94 of 144. Smart Turn got 104 of the same noisy windows right. DeepFilterNet3 stays an offline probe, not a runtime input. Record: `runs/delay-plan/denoise/result.json`, made by `eval/turn_denoise.py`.

### Check the actual packet schedule

The [32 ms replay](../eval/turn_packets.py) runs the exported graph on available audio from labelled pauses. It compares the experimental edit to the **historical** policy. The first read lands at 224 ms. A nominal 500 ms read lands at 512 ms. Counts include 1,523 endings and 1,658 unfinished pauses.

| Variant | Cut-ins | Mean ms | Within 500 ms | Within 512 ms | Actual timeouts | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Historical control | 385 | 627.0 | 697 | 1,019 | 190 | 64 |
| New weights | 386 | 625.8 | 697 | 1,038 | 189 | 64 |
| Earlier 480 ms read | 381 | 625.9 | 925 | 997 | 192 | 63 |
| New weights and 480 ms read | 381 | 623.6 | 963 | 1,019 | 191 | 63 |

Reject the new weights. They added a task-call cut-in at the original cadence. The combined variant increased task-call timeouts from 104 to 107. Moving the read changed the 500 ms count much more than it changed the average. None reduced the pooled p90 below 1,504 ms. Keep the model and schedule unchanged.

The [continuous caller-only replay](../eval/turn_vad_clock.py) also tested the historical rule with adaptive voice detection. At the usual cadence the weights changed cut-ins from 336 to 337, missed endings from 190 to 189, and decisions within 500 ms from 642 to 645. The extra cut-in fails the per-set criterion again. Historical runs now explicitly request the old hold and write under `remaining/candidate/legacy` to prevent mixed caches.

### Finish weights with the continuation hold disabled

The [finish correction](../training/model/turn_finish.py) uses 384 pooled features and 64 hidden values from the finish head. A regularized solve produces 449 coefficients including the bias. It uses no continuation score or continuation features. On 9,000 training pauses, predictions for selection came from five folds grouped by conversation. The base encoder has already seen these training split calls. The three development sets contain 3,181 separate pauses. These results use the nominal read times.

| Rule | Mean ms | Cut-ins | Within 500 ms | Missed endings | Actual timeouts |
|---|---:|---:|---:|---:|---:|
| Current default | 522.4 | 490 | 1,003 | 29 | 30 |
| Add 0.1 to finish log odds | 500.2 | 513 | 1,057 | 27 | 18 |
| Apply full correction | 445.9 | 574 | 1,126 | 22 | 0 |

**Reject both changes.** The full correction caused 65 more cut-ins on task calls alone. None of 244 alternatives to the default passed every check on each development set. A [second test](../eval/turn_first.py) restricted the correction to deadlines already scheduled in the first 500 ms. None of 51 alternatives passed either. Keep the live weights intact. The numerical correction remains in `runs/delay-plan/finish/correction.npz`.

### Reproducing the timing results

Use the training environment with `PYTHONPATH=training:python:eval`. For the no-hold experiments, run `python -m model.turn_finish`, `python eval/turn_first.py`, `python eval/turn_finish_reads.py`, `python eval/turn_smart_vad.py` and `python eval/turn_finish_vad.py` in that order. The final comparison requires a complete historical control from `eval/turn_packets.py` and `eval/turn_vad_clock.py`. The scripts protect prior fit and result files against overwriting. Use a clean output directory with the verified source caches for a new run. For the cut-in review, run `python eval/turn_cut_audit.py` and `python eval/turn_cut_words.py`, then `.venv-train/bin/python -I eval/turn_cut_transcribe.py` (about 28 minutes here) and `.venv-train/bin/python -I eval/turn_cut_real.py`.

The frozen v0.9.7 verification includes hashes of the original Python policy and decision code. The new default changes those hashes. The archived runtime at commit `dd4f617b7741e9a5eaa4a93382110ff9a6dac899` in `runs/delay-plan/v097-myGlRPlt` passed `live_lock.verify()` with the original lock unchanged. Use that runtime for historical results and the step 0 parent report. Do not attribute its locked results to the new policy.

## Goal

Callers should hear the agent sooner after they finish, and the agent should stop sooner when they interrupt. No result may get worse than in the latest build. Only weights and stored settings change: least-squares and ridge fits on the frozen encoder, folded into the one Full file, the way the Indic turn profile and the 500/800 ms interruption weights were built. No backpropagation.

## Nothing may get worse than the latest build

The parent is Full v0.9.8 paired development, `runs/full-v098/paired-development/cuewise-full.onnx`, SHA-256 `6b7f0f226971747c34da1d5653281cbc6d40e59c86c897eb189b2aa3461adbf1`. A change is kept only if every protected result below is equal or better, on the same inputs, counted the same way. A change that is worse on any one of them, even by one case, is dropped. That includes trading one extra cut-in for a shorter wait.

| Output | Protected result of the parent, on development data |
|---|---|
| Turn timing, each of the three development sets | Cut-ins, mean wait, p90 and replies within 500 ms in the table below |
| Interruptions, 430 device scenarios (`eval/paired_device.py`) | 61 / 120 timely, 20 / 310 false, 9 / 120 mistimed |
| Echo, 1,413 device pairs | 1,129 detected, 9 false flags, weakest group 171 / 232, 9 / 333 overlapping callers flagged |
| Language | The eight counts in the [v0.9.8 paired table](full-v098-paired.md#language-identification) |
| Indic turn profile | Its 12 numerical checks |
| Voice activity, noise, completion and legacy output fields | Bit-identical on the 24 pause checks (`eval/paired_validation.py`) |
| Speed | Node median and p95 no slower than the parent, in both request orders |

How the steps keep to this:
- Steps 2 to 4 add an opt-in readout, so the default outputs do not change until a candidate passes the whole table.
- Step 5 compares new settings with the parent, not only with Smart Turn.
- Step 6 leaves the 500 and 800 ms weights untouched.
- Step 7 accepts only rewrites that give identical outputs.
- Step 8 runs both files on the same new calls, and the parent stays if any check comes out worse.

## Phase 1 acceptance criteria

Keep the hold off. Check the current policy and every candidate on the same audio. Recover the historical cut-in rate while retaining shorter waits. Keep the normal first read and the current silence ceiling unless the alternative passes the timing checks. Separate effects of the finish score, the read schedule and the hard timeout.

Require no increase per development set in cut-ins, misses, mean, p90 or actual replies at the ceiling, and no drop in the number answered by 500 ms. Report changes per conversation. Development results cannot justify a default change without independent confirmation and full model checks.

## What "100x" can mean here

No delay in this stack can shrink 100 times, because each one has a floor. The targets below are the main plan's open checks. The floors tell us when there is nothing left to win.

| Delay | Historical control | Floor | Most it can improve |
|---|---:|---:|---:|
| Wait after the caller finishes (development calls, mean) | 614 ms | 200 ms, the first read | 3.1x |
| Finished turns answered within 500 ms (development) | 993 / 1,523 | 1,523 / 1,523 | 1.5x |
| Cut-ins on unfinished pauses at the historical wait | 397 / 1,658 | 148 / 1,658 with the 1.5 s ceiling | 2.7x |
| Stop after a real interruption (median, v0.9.8 paired) | 791 ms | about 300 ms (guess) | about 2.6x |
| Model time per read (Node, M2, four threads) | 19–20 ms | unknown | about 3% of the wait |

The first read sets an initial deadline. Later reads can revise it while the caller stays silent.

## Where the delay comes from (measured today)

Use `PYTHONPATH=training:python .venv-train/bin/python eval/turn_hold.py --out runs/delay-plan/hold-repeat.json` on the verified step 0 caches. The 12 development conversations contain 1,523 endings and 1,658 unfinished pauses. Weighted by endings the mean is 614 ms. Giving each set equal weight yields 600 ms. A missed ending incurs 1,500 ms in the benchmark even though the caller resumed before a reply. The earlier count of 256 combined 195 actual timeouts and 61 misses. Counts below separate them.

| Repeated-read policy or comparator | Cut-ins ↓ | Mean ms ↓ | p90 ms ↓ | Within 500 ms ↑ | Actual 1,500 ms replies ↓ | Misses ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Full parent | 397 | 614 | 1,500 | 993 | 195 | 61 |
| Current default, no continuation hold | 490 | 522 | 877 | 1,003 | 30 | 29 |
| Historical hold and timeout set to 800 ms | 547 | 500 | 800 | 993 | 0 | 23 |
| Timer at 800 ms | 413 | 813 | 800 | 0 | 0 | 28 |
| Timer matched per set to Full's mean | 723 | 615 | 667 | 339 | 0 | 9 |
| Smart Turn, single read | 414 | 909 | 1,500 | 692 | 708 | 123 |

These are simulated decisions with ideal read times. Live 32 ms packet rounding, recognition, generation and playback all add time. Removing the hold still leaves the finish score and timeout active. Both faster settings fail the cut-in check. The comparator uses 493, 626 and 667 ms respectively, selected to match each set's mean including missed-ending penalties. See `runs/delay-plan/hold-defaults.json`.

| Set | Cut-ins | Mean wait | Within 500 ms | Actual 1,500 ms replies / missed ends | First-read AUROC, Cuewise / Smart Turn |
|---|---:|---:|---:|---:|---:|
| perit | 54 / 504 | 493 ms | 253 / 339 | 25 / 5 | 0.90 / 0.76 |
| otospeech_task | 220 / 530 | 627 ms | 461 / 694 | 110 / 15 | 0.70 / 0.70 |
| open_yap | 123 / 624 | 680 ms | 279 / 490 | 60 / 41 | 0.77 / 0.69 |

1. **Holds make the long tail.** The finish score alone still sends 30 replies to the ceiling with the hold disabled. Without the hold the mean falls to 442, 539 and 554 ms, but cut-ins rise by 12, 31 and 50.
2. **Reshaping the hold does not help.** I tried hold thresholds from 0.5 to 0.9 and off, and hold lengths from 600 to 1,500 ms, with threshold and slope picked again each time. At no more cut-ins than today on any set, the best gives 597 ms against 600 ms, with fewer replies within 500 ms. Today's settings already sit on the best trade-off these scores allow.
3. **Combining scores does not help.** At the first read I combined Cuewise's finish and continuation scores with Smart Turn and the fast 4 s model, using five folds split by conversation. AUROC moves by less than 0.01 on every set.
4. **Development results do not carry over to held calls.** On these calls Cuewise beats a fixed timer at the same mean wait: 54 against 200, 220 against 313 and 123 against 210 cut-ins. Here it also leads Smart Turn on replies within 500 ms, 993 against 692. On the 54 held conversations it did neither ([v0.9.7](full-v097.md)). The settings were chosen on these three sets, so these gaps flatter Cuewise.

Changing the original thresholds alone missed the targets. The next tests use frozen encoder features and measure first and later decisions separately.

## Already tried, do not repeat

| Goal | Tried | Result |
|---|---|---|
| Turn accuracy | Blends of checkpoints from one lineage; reply-rule variants over the four reads | Flat |
| Turn accuracy | Head refits on the 384-number pooled summary; Smart Turn telephony and interview readouts on our features ([v0.9](full-v09.md)) | Did not pass; task calls lost |
| Turn accuracy | turn-1-mini's score beside our head | About 1 point |
| Turn accuracy | Combining Smart Turn's and the fast model's scores (today) | Flat |
| Reply wait | Threshold and slope search (v0.9 timer); hold threshold and length (today) | Already at the best trade-off |

## Remaining work

- **Now, Phase 1.** The extra early replies from removing the hold are timed, and every Open Yap cut-in is read (see [Where the additional cut-ins occurred](#where-the-additional-cut-ins-occurred)). Whisper base cannot label Perit and task calls, so their real mid-sentence pauses are still unseparated. Check any new finish projection against both the no-hold policy and the historical cut-in counts, and report its Open Yap mid-clause count beside them. Keep independent confirmation closed until a candidate passes.
- **Queued for Phase 2a.** Test [foreground speech and background noise](roadmap.md#foreground-speech-checks) before interruption tuning. Distinguish a detected sound from a caller starting to speak.
- **Phase 2b, evaluated.** The 300 ms interruption read meets step 6 on development data, but only one column of 1,464 does, with no margin (see step 6). Not carried to step 8.
- **Queued for Phase 5.** Profile the combined graph before any exact speed rewrites.

## Original experiment design

Steps 0–5 below describe the historical investigation. The current reply policy and release sequence above supersede the old continuation search.

Each step ends with a check. A step that misses its stop rule is recorded as used up for that goal, and the plan moves on. Fits use training splits. Choices use the validation splits, whose calls the encoder never saw. Sealed sets stay closed until step 8.

**0. Prepare.** Record the development reads into a new folder with all 11 outputs at each read. Check the source identities and verify that finish and continuation scores equal the 13 December cache. See `training/model/parent_reads.py`.

**1. Test the task-call ceiling.** Every model and fit lands at 0.70 AUROC on task calls. The labels come from who spoke next on two-channel audio, so the ceiling may come from the labels. Take 100 task-call pauses where Cuewise and Smart Turn are both confidently wrong at 200 ms. Transcribe the last 3 s with the Whisper base file on disk. Sort each error into one of four groups:
- the other speaker cut in mid-thought;
- a short acknowledgment was counted as taking the floor;
- crosstalk;
- a real miss.

Details:
- files: `eval/turn_errors.py` (new)
- done when: there is an error table by group. If most errors come from the labels, steps 2 to 4 are judged on perit, open_yap and eot-bench, and we agree that before fitting.

**2. New pooling on the frozen encoder.** At each read, save small summaries of the frozen v0.9.8 encoder's frames, about 6 KB per window:
- the last frame;
- the mean of the last 0.25, 0.5, 1, 2 and 4 s;
- the current attention pool;
- the hidden layers of the finish, continuation and completion heads.

Fit ridge readouts on the training splits of otospeech_280h, otospeech_task, perit and open_yap. Those are 360 conversations, folded by conversation. Fit the first read separately from the later reads. Fold the winner into the graph as an opt-in turn profile, like `indic_v1`.
- files: `training/model/turn_pool.py`, `training/model/turn_pool_build.py`, `training/model/tests/test_turn_pool.py` (all new)
- done when: the graph's output equals the numpy readout within 1e-5, and the other ten outputs are bit-identical on the 24 pause checks of `eval/paired_validation.py`.
- stop rule: pooled first-read AUROC on validation must rise by at least 0.02, with no set going down.

**3. Prosody from the spectrum.** Add energy slope, spectral tilt and the length of the last voiced stretch to the step 2 readout. All three are computed inside the graph from the log-mel input.
- files: `training/model/turn_pool.py`
- stop rule: as in step 2, measured over the step 2 result.

**4. Donor features in the same file.** Add turn-1-mini's and Whisper base's pooled states to the readout. Charge their compute: keep a donor only if the wait it saves at equal cut-ins is larger than the time it adds at every read.
- files: `training/model/turn_donor.py` (new)
- stop rule: as in step 2, after subtracting the added time.

**5. Pick the reply settings again for the new scores.** Search threshold, slope, hold threshold and hold length together. Do this separately for repeated reads and for Pipecat's single read. On every set, a setting must match or beat the parent on all four of these:
- cut-ins;
- replies within 500 ms;
- p90;
- mean wait.

Among the settings that pass, pick the lowest mean wait. Report Smart Turn and a timer matched to the same mean wait beside it, as the main plan asks.

Details:
- files: `training/model/repeated.py`; `python/cuewise/runtime.py` only if hold settings move into the file
- done when: there is a table of the parent, the new settings, Smart Turn and the matched timer on every development set, plus `eval/pipecat_run.py` on the validation calls.

**6. Stop sooner on interruptions.** Add a 300 ms read with its own least-squares projection, fitted on training calls, beside the 500 and 800 ms reads.
- files: `training/model/wide_deadlines.py`, `python/cuewise/_streaming.py`, `python/cuewise/runtime.py`, `js/voice.test.mjs`
- done when: on the 430 development device scenarios of `eval/paired_device.py`, timely stops are at least 61 of 120, false stops at most 20 of 310, mistimed stops at most 9 of 120, and the median stop time is below 791 ms. The 500 and 800 ms weights and the echo outputs stay identical.
- stop rule: any rise in false or mistimed stops, or any fall in timely stops.

**7. Speed.** Profile features, encoder, heads, worker transport and queueing separately. Apply only rewrites that keep every protected output identical.
- files: `eval/latency.py`, `js/live-pair.mjs`, `training/model/pack_full.py`
- done when: the paired Node benchmark beats Smart Turn on both median and p95, in both request orders, with all 11 outputs, and is no slower than the parent.

**8. Freeze and confirm once.** Combine the steps that passed and rebuild from the recipe. Record hashes and the test-ledger entry. Then score new confirmation calls once with both the candidate and the parent, as the v1 release plan describes. The 54 held conversations were already spent on v0.9.7.
- done when: there is a pass or fail report against the main plan's checks for turn timing, interruptions and speed, with the candidate and the parent side by side. If any check is worse than the parent, the parent stays.

## What can break

- **Stored settings.** Reply settings are read from the file in one place, `python/cuewise/runtime.py:123-139`, and the Node client goes through the same Python worker. A new key that the runtime does not read is silently ignored.
- **Interruption timing.** The read times are fixed at 500 and 800 ms in `python/cuewise/_streaming.py:9` and `python/cuewise/runtime.py:284`. A third read adds work to the one Node worker queue.
- **Fit bias.** The encoder saw the training splits, so fits look better there than on new calls. Decisions therefore use the validation splits only. Twelve validation conversations are few, so every result reports counts per set and resamples by conversation.
- **Reproducibility.** Keep historical and current results in separate directories. Preserve the input caches and the original lock.

## Decisions

1. Floors as the meaning of "100x": accepted with the plan on 19 December.
2. Disk space. Nothing inside the repo is a safe deletion:
   - the old runs `v4-phone`, `v6-calls`, `v7-repair`, `v7-repair2` and `hf-floor2` are inputs to the v0.7 recipes;
   - `runs/base-4s` is used by the reproduce command in the roadmap;
   - `training/data/full_v096_val` is read by `eval/room_dev.py`, `eval/wide_calls.py` and `eval/fresh_duplex.py`.

   Outside the repo, the Trivy database cache (1.9 GB) and the npm cache (542 MB) are rebuilt automatically when next needed. Nothing is deleted without your yes.
3. Keep continuation out of the default reply decision. Defer background noise changes to Phase 2a. Phone detection and speaking-rate adaptation are out of scope.
