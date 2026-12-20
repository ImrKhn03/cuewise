# Cuewise Full v1 release plan

19 December 2026 · [Research roadmap](roadmap.md) · [Frozen results](full-v097.md) · [Measurements](full-v097.json)

[Full v0.9.8 paired development results](full-v098-paired.md) cover the language and echo edits. The [room filter preview](room-filter.md) adds revised interruption weights and a spectral filter for transcription. The development build missed the speed and echo targets. The reserved evaluation remains unopened.

**Decision today — keep v0.9.7 in local evaluation.** Aim to produce a reproducible candidate and a pass/fail report in the next two working days. Production depends on the evidence below. Keep one eight-second ONNX model with all 11 outputs, 48 language labels and the existing Python and Node interfaces. Node uses a local Python worker. No second inference model is required for Cuewise.

The current host keeps control of speech, cancellation and routing during evaluation. Keep the microphone console separate from the release package. Its completion is useful for manual checks. Work on the model and recorded replays can proceed independently.

## Start with why the agent keeps talking

All six saved v0.9.7 playback replays matched their completion hashes. Applying the [scoring rules](../eval/live_summary.py) to the device simulations gives four mutually exclusive outcomes for interruptions. The last column measures a separate group of acknowledgments.

| Calls | Timely stop | Aligned read, low score | No aligned read, no stop | Mistimed stop | False stops on acknowledgments |
|---|---:|---:|---:|---:|---:|
| Multilingual, 166 interruptions | 68 | 63 | 22 | 13 | 29 / 325 |
| English, 104 interruptions | 32 | 50 | 7 | 15 | 25 / 324 |

Count the first stop only. A timely stop needs an estimated start within −150 to +350 ms of the label and a stop within 0–1,000 ms. For cases with no stop, look for a read using an aligned start. Every aligned read in that category scored below 0.5. The local records are in `runs/full-v097/confirmation/live-*-device.jsonl`.

**The biggest opportunity is the interruption score.** Of the 63 multilingual misses with a low score, 33 had the same failure with all three playback mixes. The corresponding English count was 25 of 50. A better room filter alone may leave many of those misses. Meanwhile 20 of 29 multilingual and 15 of 25 English false stops came at the 500 ms read. Lowering the threshold everywhere risks making those errors worse. These are diagnostic counts on previously evaluated calls with automatic labels. They cannot establish the cause of each error or validate the next model.

**English response timing also needs work.** On 314 finished English turns, Full scheduled 187 replies within 500 ms (59.6%) and Smart Turn with one read scheduled 212 (67.5%). The 8.0 percentage point gap exceeds the five-point pilot target. Full made 96 fewer early replies on unfinished English pauses. Protect that gain when speeding up replies. On the multilingual set Full was ahead on the 500 ms measure, 325/482 versus 288/482. These are simulated deadlines, excluding processing and speech generation.

## Release checks by phase

Follow the [release sequence](roadmap.md#release-sequence). The original two-day estimate covered assessment only. The time needed to pass depends on the results.

| Order | Work on development data only | Evidence to keep |
|---|---|---|
| Baseline | Pin the exact Full, Smart Turn and current host configurations. Run the same synchronized microphone and playback packets in both clients. Check sample rates, silence, muted starts, resume, timeout and call reset. | File hashes, thresholds, event times and all 11 fields. Reject missing fields, silent fallback to a different model or cross-call state. |
| 1 · Timing | Replay early decisions on finished and unfinished English and Hindi turns. Keep the continuation hold off. Compare changes to finish weights and the host timer separately. | Report decisions within 500 ms, early replies, misses, p90 and time to first audio. Keep one-read and repeated-read results separate. |
| 2a · Caller speech | Run the [foreground speech checks](roadmap.md#foreground-speech-checks) before changing interruption weights. Separate quiet callers, nearby noise, distant voices and playback. | Reduce false starts and premature ends at matched caller recall. Preserve timing and quiet speech. Require zero dropped replies, unintended responses or playback stops caused by the fixed noise-only cases. |
| 2b · Interruptions | Keep the encoder fixed. Compare the existing 500 and 800 ms weights against separate small weight updates. Use brief corrections, quiet interruptions and acknowledgments as contrasting examples. Test the live VAD clock and supplied starts separately. | Timely, missed, false and mistimed stops by playback type and read. Keep an edit only if it improves the agreed primary outcome without a protected regression. |
| 2b · Echo | Test echo weights separately with playback alone and the same playback plus a real caller. Include movement, reference delay, clipped audio and missing reference. Replay both changes together. | Per-device results and changes in stopped callers. Investigate the weakest group even when the average passes. |
| 3 · Languages | Evaluate the v0.9.8 language projection on development calls, phone audio, short speech and language switches. Compare 48-way identification and optional language lists. | Per-language results including wrong-list cases, abstentions and regressions on existing labels. |
| 4 · Remaining skills | Check completion, provider hints, early drafting and the separate recording path. | Validate cancellations and withholding of unreviewed audio. |
| 5 · Speed | Profile audio processing, model execution, worker communication and queues separately. Test one exact optimization at a time, including buffers and scheduling. | Numerical parity for unchanged outputs, all-feature CPU timings and real-time packet backlog at 1, 4 and 8 callers. Discard any speedup that drops a feature or changes a protected output. |
| 5 · Consolidation | Combine only the changes that pass development checks. Rebuild from the recorded recipe and freeze the file, policy, runtime, evaluation code and data lists. | One candidate, a comparison with the parent and a decision on whether to spend the reserved evaluation. If development checks fail, keep the data unused and record what failed. |

**Work already available.** The local v0.9.8 language experiment (`style-b.log` versus `lid-screen.log`) improved from 839 to 1,428 correct on 2,273 development clips and from 219 to 463 on 1,518 augmented clips. The interruption experiment (`residual-a.log`) changed device results from 60 to 61 correct stops and 22 to 19 false stops. The weakest echo development group still reached only 72.8% detection (`echo-residual.log`). These are separate experiments in `runs/full-v098/`. No integrated v0.9.8 model has passed evaluation.

## What masking covers in v1

The Python `RedactionStream` and Node `ReviewedRecording` helpers buffer a separate copy of the recording. The host supplies finalized word times and sensitive spans. Release only reviewed intervals, including padding, and discard pending samples on timeout or shutdown. Keep this work off the live turn detector's path.

The microphone console no longer has these switches: its Agent calls run in Pipecat, which keeps no turn recording to mask. When it had them, **Mask personal data in each turn's recording** applied after transcription and **Hide masked words from the reply model too** replaced detected words in the text sent to the reply provider. ElevenLabs still received original speech. Digits and tokens containing @ trigger built-in rules. Spoken numbers, names and addresses require additional detection. The 11-output model cannot identify all sensitive words from audio.

The [second local speech-to-speech preview](digit-context.md) adds two experimental outputs to a separate Full build and handles timing internally. On 44 new synthetic digit sequences it exposed some audio in 18, compared with 19 on the first graph. Keep automatic filtering out of the live path. When testing an explicitly private prompt, switch privacy on before asking, keep it on through corrections and confirm that the filtered sink receives silence. Test connected speech, other sensitive information and provider retries before considering any live integration.

## Release checks

**Noise suppression stays experimental.** Run the same microphone and playback tracks with browser processing on and off. Include a distant competing speaker, a quiet caller, keyboard clicks, steady fans and brief corrections. Track false starts, canceled replies, false stops, missed corrections, transcript errors and first audible reply. Repeat on each device and language group. Require evidence on actual room recordings before enabling the filter in a production stack.

Use [the existing targets](roadmap.md#what-to-do-next) and [recorded-call screens](../eval/recorded-gates.json). Additional proposed targets below are planning choices. Fix them before opening the next evaluation results.

| Check | What would justify promotion |
|---|---|
| Turn timing | Compare Smart Turn one-read and repeated, a fixed 800 ms timer and a timer matched for mean delay. Use the same VAD and audio per stack. Require fewer cut-ins than Smart Turn and the matched timer at comparable delay, with the share handed off within 500 ms no more than five percentage points behind Smart Turn. Also report missed replies, p90 waits and time until the caller actually hears the agent. |
| Interruption and live VAD | Require more timely stops than v0.9.7 without more false or mistimed stops on paired calls. Count missed speech starts as misses. For automatic cancellation I propose ≥80% timely stops and ≤3% false stops on acknowledgments in each launch group. Include the actual time playback stops. Keep cancellation off where evidence is insufficient. |
| Echo | Require ≥80% detection and ≤1% false echo on overlapping callers **in each device group**. The primary v0.9.7 sample had 244/300 detections and 4/300 false flags. Even 3/300 would only meet the observed limit. Report uncertainty and collect more independent devices before claiming a reliable 1% ceiling. |
| Language | Keep all 48 language labels. Protect the original 23 languages and English and Hindi results. Require ≥70% whole-clip and ≥55% three-second accuracy on the added 25 as a group. The last results were 45.3% and 28.5%. Require ≥80% recorded-call recall separately for English and Hindi. Assess routing errors on real calls before enabling any language. |
| Speed | With all 11 outputs including raw echo, beat Smart Turn on both median and p95 in both orders of 128 matched warm Node requests with four CPU threads. Full lost both medians last time. Separately verify sustained 32 ms streaming without dropped packets or growing lag at the stated capacity. Report first-audio latency and worker count per machine. |
| Remaining features | Check noise against real channels and completion against unfinished thoughts. Keep legacy output fields compatible with the revised [scope](roadmap.md). Compare to v0.9.7 on the same inputs. Exercise provider hints, cancellable drafts and timed masking in both host clients. A correction must invalidate stale drafts. Missing timestamps must prevent release of unreviewed audio. |

## First manual checks after the console is ready

| Caller scenario | Expected behavior |
|---|---|
| “I need a ticket from …” followed by a thinking pause, then “Pune to Delhi.” | Wait through the pause. Cancel any pending reply on resumed speech. Give one answer after the destination. |
| A quiet “mm-hmm” while the agent speaks, then a separate trial with “No, wait, change the date.” | Continue for the acknowledgment. Suggest a stop for the correction. Check the first decision timestamp and any audible delay separately. |
| Speakerphone playing the agent alone, then the same playback with a second speaker nearby | Avoid a stop on playback alone. Keep the real caller audible to the interruption detector. Repeat with a delayed reference. |
| “Kal ki booking … actually, make it Friday” with an English-only shortlist | Expose the unrestricted prediction and out-of-list signal. Reject stale drafts after the correction. A forced shortlist winner cannot prove language recognition. |
| Two simultaneous test calls, a disconnect mid-draft and a restart | No reply, audio, timing state or transcript crosses calls. Withhold unreviewed recording segments on failure. |

## How to earn a release

1. **Confirm once.** The staged pool includes 2,304 FLEURS clips, 3,132 CommonLanguage clips, six room groups and 29 additional conversations. [Five English calls reuse voices](../eval/wide_calls.py) and must be reported separately. The remaining calls are Hindi and Russian. Check recording and speaker overlap, document unknowns and report counts per group. Do not combine repeated mixes of one utterance as independent examples. Estimate 95% intervals by resampling whole calls or recording IDs. A result compatible with no gain stays inconclusive. A failed run becomes diagnostic evidence. Use new confirmation data after a change.
2. **Fill the real-call gaps.** Start with English including Indian accents, Hindi and Hinglish. I propose Tamil, Telugu, Bengali, Marathi, Spanish, French and German as the next pilot groups. Test native speakers, code switches, names, numbers, quiet “yes” replies and mid-sentence corrections. The 29 calls cannot validate all those groups. Test unrestricted recognition, a correct shortlist and an intentionally incomplete list. Preserve the unrestricted result and let the host fall back when the list is unreliable.
3. **Pilot on both stacks.** After the console is ready, manually check a headset, laptop speaker and phone speaker in quiet and noisy conditions. Use authorized recordings or consenting testers. Label when speech starts, when it should yield and when it actually stops. Run paired predictions without affecting callers for at least 200 turns each on Pipecat and the Node stack. Include genuine interruptions and acknowledgments in sufficient numbers to judge them separately. Then run a limited live comparison for actual first audio. Keep vendor delays separate from Cuewise processing.
4. **Rehearse installation and rollback.** Pin the model by SHA-256 in both clients. The source checkout defaults differ — [Python](../python/cuewise/runtime.py) loads Smart Turn v3.2 and [Node](../js/voice.mjs) loads Full v0.9.4. The evaluation archive directs Node to its bundled file. Test a clean install outside the checkout, a missing or wrong model, concurrent calls, worker restart and a long call. Package one model, versioned clients, checksums, notices, model card, per-language results and rollback steps. Exclude credentials and recordings.
5. **Make the go/no-go decision.** Hold production if a required check fails, evaluation is incomplete or a critical defect is open. Block on leaked audio, crossed call state, stale replies, unreviewed recording output or a crash. For a passing build, start with a small monitored group. Keep the previous host policy and model available as a pair. On a critical defect or a breached launch limit, switch new calls back, disable affected actions immediately and check recovery before expanding.

A private evaluation build can keep experimental scores visible while the host controls actions. A public v1 needs a recorded decision for every check, reviewed redistribution terms and explicit release approval. A zero-defect guarantee would exceed what the tests can establish.
