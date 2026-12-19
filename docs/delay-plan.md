# Shorter delays with weight-space edits

19 December 2026 · Part of the [Cuewise development plan](roadmap.md), Phases 1, 2 and 5, and of the [v1 release plan](v1-release-plan.md), Day 1·2, Day 1·4 and Day 2·2 · **Approved 19 December. Nothing built yet.**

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
| Voice activity, phone, noise, rate, completion | Bit-identical on the 24 pause checks (`eval/paired_validation.py`) |
| Speed | Node median and p95 no slower than the parent, in both request orders |

How the steps keep to this:
- Steps 2 to 4 add an opt-in readout, so the default outputs do not change until a candidate passes the whole table.
- Step 5 compares new settings with the parent, not only with Smart Turn.
- Step 6 leaves the 500 and 800 ms weights untouched.
- Step 7 accepts only rewrites that give identical outputs.
- Step 8 runs both files on the same new calls, and the parent stays if any check comes out worse.

## What "100x" can mean here

No delay in this stack can shrink 100 times, because each one has a floor. The targets below are the main plan's open checks. The floors tell us when there is nothing left to win.

| Delay | Today | Floor | Most it can improve |
|---|---:|---:|---:|
| Wait after the caller finishes (development calls, mean) | 600 ms | 200 ms, the first read | 3x |
| Finished turns answered within 500 ms (development) | 993 / 1,523 | 1,523 / 1,523 | 1.5x |
| Cut-ins on unfinished pauses at today's wait | 397 / 1,658 | 148 / 1,658 with the 1.5 s ceiling | 2.7x |
| Stop after a real interruption (median, v0.9.8 paired) | 791 ms | about 300 ms (guess) | about 2.6x |
| Model time per read (Node, M2, four threads) | 19–20 ms | unknown | about 3% of the wait |

The reply wait is set by how sure the model is at the first read, not by compute.

## Where the delay comes from (measured today)

Development calls only: perit, otospeech_task and open_yap validation, 3,181 pauses from 12 conversations. These are the cached v0.8 reads of 13 December. v0.9.7 and v0.9.8 have the same turn and continuation outputs. The cache guard refuses these reads only because `python/cuewise/runtime.py` changed after recording. The graph, audio rows, reader and feature extractor hashes all match. The three scripts are in `/private/tmp/claude-501/s/646227429595/scratchpad/`: `delay_breakdown.py`, `fusion.py` and `hold_frontier.py`. That folder is temporary.

| Set | Cut-ins | Mean wait | Within 500 ms | Finished turns held to 1,500 ms | First-read AUROC, Cuewise / Smart Turn |
|---|---:|---:|---:|---:|---:|
| perit | 54 / 504 | 493 ms | 253 / 339 | 30 | 0.90 / 0.76 |
| otospeech_task | 220 / 530 | 627 ms | 461 / 694 | 125 | 0.70 / 0.70 |
| open_yap | 123 / 624 | 680 ms | 279 / 490 | 101 | 0.77 / 0.69 |

1. **Holds make the long tail.** Every finished turn that waits the full 1,500 ms does so because the continuation hold fired. Without the hold the mean falls to 442, 539 and 554 ms, but cut-ins rise by 12, 31 and 50.
2. **Reshaping the hold does not help.** I tried hold thresholds from 0.5 to 0.9 and off, and hold lengths from 600 to 1,500 ms, with threshold and slope picked again each time. At no more cut-ins than today on any set, the best gives 597 ms against 600 ms, with fewer replies within 500 ms. Today's settings already sit on the best trade-off these scores allow.
3. **Combining scores does not help.** At the first read I combined Cuewise's finish and continuation scores with Smart Turn and the fast 4 s model, using five folds split by conversation. AUROC moves by less than 0.01 on every set.
4. **Development results do not carry over to held calls.** On these calls Cuewise beats a fixed timer at the same mean wait: 54 against 200, 220 against 313 and 123 against 210 cut-ins. Here it also leads Smart Turn on replies within 500 ms, 993 against 692. On the 54 held conversations it did neither ([v0.9.7](full-v097.md)). The settings were chosen on these three sets, so these gaps flatter Cuewise.

Settings and score arithmetic are used up for the reply wait. Only better information at the first read can move it. That means new readouts from the encoder's frames, which the main plan's Phase 2 lists first.

## Already tried, do not repeat

| Goal | Tried | Result |
|---|---|---|
| Turn accuracy | Blends of checkpoints from one lineage; reply-rule variants over the four reads | Flat |
| Turn accuracy | Head refits on the 384-number pooled summary; Smart Turn telephony and interview readouts on our features ([v0.9](full-v09.md)) | Did not pass; task calls lost |
| Turn accuracy | turn-1-mini's score beside our head | About 1 point |
| Turn accuracy | Combining Smart Turn's and the fast model's scores (today) | Flat |
| Reply wait | Threshold and slope search (v0.9 timer); hold threshold and length (today) | Already at the best trade-off |

## Not tried yet

- Readouts from the encoder's per-frame states with new pooling.
- Prosody measured on the input spectrum: energy and spectral tilt over the last 300 ms, and the length of the last voiced stretch.
- Donor features rather than donor scores, in the same file. turn-1-mini and Whisper base are already on disk.
- A first interruption read at 300 ms after the caller starts, beside 500 and 800 ms.
- Exact graph rewrites for speed, after profiling.

## Steps

Each step ends with a check. A step that misses its stop rule is recorded as used up for that goal, and the plan moves on. Fits use training splits. Choices use the validation splits, whose calls the encoder never saw. Sealed sets stay closed until step 8.

**0. Prepare.** Free at least 5 GB of disk (decision 2). Confirm Codex is idle and agree which files are mine. Record the development reads again with the current runtime into a new folder, with all 11 outputs at each read.
- files: `training/model/record_reads.py`
- done when: the three sets load through `model.repeated.load` without the runtime bypass, and finish and continuation scores equal the 13 December cache.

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
- **Shared tree.** Codex edits the same folder. `runtime.py`, `_streaming.py` and the `wide_*.py` modules are shared. 314 files have been uncommitted since 13 December.
- **Disk.** 4.8 GB is free, below the 5 GB floor. Feature caches stay small and are deleted after use.

## Decisions

1. Floors as the meaning of "100x": accepted with the plan on 19 December.
2. Disk space. Nothing inside the repo is a safe deletion:
   - the old runs `v4-phone`, `v6-calls`, `v7-repair`, `v7-repair2` and `hf-floor2` are inputs to the v0.7 recipes;
   - `runs/base-4s` is used by the reproduce command in the roadmap;
   - `training/data/full_v096_val` is read by `eval/room_dev.py`, `eval/wide_calls.py` and `eval/fresh_duplex.py`.

   Outside the repo, the Trivy database cache (1.9 GB) and the npm cache (542 MB) are rebuilt automatically when next needed. Nothing is deleted without your yes.
3. Commit the current working tree before step 0.
4. Whether Codex is still working in this folder, and which files it owns.
