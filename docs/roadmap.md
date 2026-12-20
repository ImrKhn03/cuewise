# Cuewise development plan and road to v1.0

19 December 2026 · Imran Khan · Research and engineering plan

**Current priority — turn timing.** Complete [the delay checks](delay-plan.md) before starting the next capability. Keep the incumbent if a candidate regresses. Continue in order through interruptions and echo, multilingual accuracy, remaining skills, consolidation and release validation.

**Timing policy, 19 December.** The default reply no longer waits on the continuation score. The finish score and silence rule remain active. This user-selected change increases premature replies on development calls. Keep Phase 1 open until the [timing checks](delay-plan.md) pass. No experimental projection has been promoted.

**Scope change, 19 December.** Phone detection and speaking-rate adaptation are out of scope. Preserve existing output fields for client compatibility. Continue testing conversational accuracy on telephone audio.

**[First release plan](v1-release-plan.md)** · Two working days to assess a candidate, followed by independent checks, a pilot and a rollback rehearsal. Full v0.9.7 remains the evaluation baseline.

**[Room noise and interruption update](room-filter.md)** · A single experimental v0.9.8 file now includes spectral suppression. The revised interruption weights retained 61 timely stops and reduced false stops to 19. On six simulated distant voices, the console filter reduced starts from six to two while waiting for a reply. Automatic digit masking still leaks speech.

**[Full v0.9.8 paired development build](full-v098-paired.md)** · The live client replayed 430 device scenarios. False stops fell from 22 to 20 at 61 timely stops. The median still trails Smart Turn. See the [previous build](full-v098-development.md) for the starting weights.

**[Speech-to-speech digit experiment](digit-context.md)** · A separate Full graph uses 160 ms blocks with 160 ms of lookahead. It muted 26 of 44 fresh digit sequences completely, up from 25 on the previous graph. Keep automatic filtering out of live calls. Both clients now support explicit muting for a known private part of a synthetic call.

**Ready for local evaluation** — [Full v0.9.7](full-v097.md) has one eight-second model with 11 outputs, a language shortlist, an optional Indic endpoint profile and live microphone and speaker input. [Run the Node or Python example](live-quickstart.md) and [review the full measurements](full-v097.json). The JavaScript client uses one persistent local Python worker.

| What matters | Result on the frozen build | Decision |
|---|---|---|
| Early replies and delay | On 30 multilingual calls, 442 early replies vs 479 for Smart Turn and mean delay 576 vs 723 ms. On 24 English calls, 276 vs 372 and 646 vs 622 ms. | Include one read, repeated reads and delay-matched timers. The 800 ms timer cut in less often on both sets. |
| Live interruptions | With device playback on multilingual calls, 68 / 166 correct stops vs 18 for the earlier detector. Unwanted stops rose from 21 to 29 / 325. | Log decisions and leave cancellation to the host. |
| Echo | 244 / 300 detected, 4 / 300 callers mistaken for echo on the primary set. | Missed the 1% limit by one caller. |
| Language | Original 23 full-clip results improved from 352 to 454 / 552. The 25 additions reached 272 / 600 full and 171 / 600 short. | Both new-language targets failed. Limit language lists to known caller populations. |

**Earlier evaluation.** The [v0.9.6 graph](full-v096.md) preserved the 500 ms read and added Pipecat intent and speech evidence at 800 ms. On 31 new English conversations with the same schedule for both models, it caught 64/121 interruptions versus 46 with unrelated synthetic playback and 79 versus 76 with partner playback. False stops fell from 65 to 58 and from 26 to 21 out of 310 acknowledgments respectively. Pure playback stopped twice in 297 cases. The new graph passes these aggregate checks, with room for improvement in both recall and false stops. [Runtime instructions](late-quickstart.md) and [measured results](full-v096.json) cover the two reads and the separate VAD experiment.

**Keep one Full model.** The [v0.9.4 evaluation](full-v094.md) preserves the eight-second context, 11 outputs and the existing turn weights. It improves the echo check and offers separate interruption weights for a read 500 ms after a confirmed caller onset. Leave the timed read off when the host cannot supply that timing. Keep automatic cancellation disabled during evaluation.

**Voice activity.** The [v0.9.3 candidate](full-v093.md) adds voice activity detection to the ten existing audio outputs. On 25,000 frames from ten calls it detected 97.7% of the speech frames marked by Silero and flagged 5.8% of the remaining frames. The labels come from the teacher used to train the VAD. Check independent human labels before changing live behavior.

**Turn evidence.** The [v0.9.2 audit](full-v092.md) covers 500 pauses on 10 English conversations with 20 speaker IDs absent from our earlier otoSpeech data. Full cut in 121/392 times, the 800 ms timer 138, Smart Turn with one read 178, and Smart Turn with repeated reads 194. Mean decision waits were 637, 813, 694 and 558 ms respectively. Full kept the original turn computation. The [older follow-up](full-v09.md) reused 42 speaker IDs and informed development. Keep the new English calls out of future claims of independent confirmation.

**Interruption transfer.** The [v0.9.5 study](full-v095.md) copies Pipecat's intent layers into a single Full file. The first edit improved both synthetic playback simulations. In one it caught 82/299 interruptions versus 66 and made 95 false stops versus 126. With the original conversation partner it also caught more interruptions, but false stops rose from 28 to 42. A conservative follow-up still made 34 false stops and lost two detections in that condition. The donor may have seen some replay speakers. Neither edit passes the release criteria.

**Current decision.** Leave the checkout defaults unchanged. Python's `Cuewise.load()` selects Smart Turn v3.2 and Node's `loadFull()` selects Full v0.9.4 in the checkout. Pass the same explicit Full file to both clients for evaluation and verify its hash. Use the v0.9.7 package to compare decisions alongside the agent. Use the live stream for estimated starts or the fixed read for known timestamps. Keep the optional room guard off by default. It reduced playback-only windows containing activity, but new false starts rose from 108 to 113 windows out of 297. A VAD start indicates speech on the microphone and can include playback echo. Require a separate interruption decision. A VAD end indicates a gap that still needs a turn decision. Keep production cancellation and language routing with the current host. See the [measurement record](full-v094.json) for settings, replays and hashes.

[Next steps](#what-to-do-next) · [Scoreboard](#scoreboard) · [Seven phases](#release-sequence) · [Capabilities](#capability-register)

## What to do next

1. **Finish turn timing first.** Keep the continuation hold disabled. Compare against the current deadline and the historical cut-in count on identical recordings. Use the [32 ms tests](delay-plan.md) before judging an improvement. Separate the time to decide from the time to hear speech. Keep the other phases queued.
2. **Verify caller speech before tuning interruptions.** Start with the [foreground speech checks](#foreground-speech-checks). Then compare correct, unwanted and mistimed stops for both estimated and supplied starts. Require no regression on independent calls. On fresh device recordings require at least 80% echo detection and at most 1% false flags on callers per group.
3. **Improve short, multilingual calls.** Learn on more voices and channels in English, Indian and European languages. Compare donated weight projections with direct fits. Keep a donor only if it helps. Check 48-way results and realistic shortlists separately. The 25 additions need at least 70% whole and 55% three-second accuracy, with protected English, Hindi and existing-language performance retained.
4. **Check remaining skills and speed.** Verify each skill in the release sequence below. Run the packaged Node and Python clients outside the checkout and check all protected outputs. Compare warmed Node clients on the same 128 windows in opposite orders with four CPU threads. Require both median and p95 to improve in both runs with all outputs. Measure 1, 4 and 8 simultaneous requests separately.
5. **Validate the complete agent.** Seal the chosen file and settings before reading new evaluation outcomes. Include genuine caller accents, code switches, digits and corrections. Measure speech-to-text, drafting, first audible response and masking with the host stack. Verify the caller's consent and data handling before using production recordings. A release date depends on those checks.

## Completed encoder experiment with Whisper base

The four-second reference had 8.15 million parameters. The experimental Whisper base checkpoint had 20.50 million. A frozen-encoder probe on 6,533 validation pauses found 56.1% cut-offs for Whisper base versus 56.3% for the Cuewise encoder. The gap was larger on support calls, 18.8% versus 22.1%, but that set has only seven recordings. The probe used a different classifier from the deployed models.

**Completed on 13 December.** The trained Base checkpoint passed three of four checks. At a 300 ms mean wait budget, cut-ins fell from 22.90% to 19.22% on support calls and from 60.56% to 54.16% pooled across 6,533 pauses. English AUROC fell from 0.9812 to 0.9666, below the required 0.97. Hindi reached 0.9924. The 21 other languages were unavailable. The largest remaining call error was on OtoSpeech Task (68.77% cut-ins). Three encoder-weight edits also missed the English requirement. Stop before the test set. The [measurement record](repeated-v08.json) preserves the results.

To reproduce the comparison from the repository root, choose a fresh report path.

```bash
PYTHONPATH=training:python .venv-train/bin/python -m model.base_gate \
  --candidate runs/base-4s/last.pt --reference runs/v0.8/fast.pt \
  --out runs/base-4s-validation-repeat.json
```

The [validation command](../training/model/base_gate.py) implements the amended plan recorded in `runs/test-ledger.jsonl`. All three conditions must pass.

| Validation measure | Required result against the four-second reference |
| --- | --- |
| Support-call false cut-offs at a 300 ms mean wait budget | At least 2.0 percentage points lower |
| Same measure pooled over all four call sets | At most 1.0 percentage point higher |
| Turn-ending AUROC on English and Hindi clips | At least 0.97 on each |

**Decision.** The English check failed. Keep the existing Full encoder, leave the test split untouched and focus on the task-oriented errors. Preserve all eleven outputs when evaluating future weight changes.

This run covers English and Hindi only. The other 21 languages’ training audio was unavailable. Passing the test above says nothing about their retention. The command performs validation only and does not launch a test or change the deployed model.

## Scoreboard

### What callers experience

These are historical Pipecat replays using recorded caller audio and the framework’s voice detector and turn strategy. A cut-in means the strategy stopped the user turn during a labelled mid-turn silence or within 250 ms of speech resuming. Delay ends at handoff to the agent. Speech recognition, generation and voice playback were absent.

| English model | Mid-turn cut-ins ↓ | Mean handoff ↓ | Median ↓ | 90th percentile ↓ | Within 500 ms ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smart Turn v3.2 | 31.7% | 899 ms | 220 ms | 3,156 ms | 78.0% |
| Cuewise v0.7 | 23.0% | 615 ms | 224 ms | 1,660 ms | 76.7% |
| Cuewise v0.8 Full | 14.8% | 872 ms | 242.5 ms | 2,471 ms | 60.7% |
| Cuewise v0.8 Fast | 12.9% | 913 ms | 346 ms | 2,540 ms | 55.4% |

- **English.** Across 2,303 mid-turn silences and 1,744 turn endings, Full reduced cut-ins by 16.9 percentage points versus Smart Turn. The paired 95% interval was 14.7–19.1 points. The mean delay difference ranged from 81 ms faster to 29 ms slower.
- **Hindi.** Across 674 mid-turn silences and 400 turn endings, Full cut in 24.8% of the time versus 47.8% for Smart Turn. Mean handoff was 711 versus 630 ms. Hindi turn timing and Hindi language identification are separate tasks.
- **Our engine.** The earlier v0.7 run broke 27 of 164 turns versus 17 for Smart Turn. Repeat that comparison with the current runtime as a regression check. Reserve fresh calls for the final decision.

### What the CPU spends

Median time per prediction, including features and policy, ranged across four validation sets as follows. Each set contributed 64 examples. One CPU thread ran each graph in rotating order while training was active.

| Graph | Median by set | Use |
| --- | ---: | --- |
| Smart Turn | 72–92 ms | Baseline |
| Fast, 4 s | 35–45 ms | Seven outputs |
| Pause, 4 s | 31–40 ms | Two outputs on the reply path |
| Trial, 3 s | 24–30 ms | Experimental. Changed 46 of 256 actions or deadlines versus Fast |

Pause reproduced both Fast scores and all actions and deadlines on 256 examples. Both graphs also agreed on 138 labelled decisions across two tracks of **one** support call. They share the same turn weights. Removing unused work speeds inference without changing the policy’s preferred wait. The earlier 19.8 ms Fast result measured inference on precomputed features. It excludes feature extraction and cannot be used as the end-to-end timing.

**Earlier speed check.** v0.9.6 took 20.68 and 21.96 ms with all outputs on pauses, versus Smart Turn at 21.04 and 21.28 ms. The optional late read added 2.8–3.0 ms to v0.9.4. A reliable all-output speed lead remains open.

**Previous timings.** The lower-load repeat measured 19.71 and 21.49 ms for ordinary v0.9.4 pauses versus 22.74 and 24.01 ms for Smart Turn. The all-output medians were 23.22 and 24.13 ms. The [equal-request comparison](full-v095.md#latency) put v0.9.5 at 21.87 and 21.54 ms with all eleven outputs on pauses, compared with 21.12 and 21.31 ms for Smart Turn. Each model won half the paired requests. The optional transfer added 1.5–1.7 ms over v0.9.4 during the 500 ms interruption check. On a busy M2, Full v0.9.4 took 69.38 and 78.93 ms at the median for ordinary Node pauses. Smart Turn took 78.29 and 87.31 ms in the same two runs. Ordinary requests omit the echo diagnostic when playback is absent. Returning all 11 scores took 81.70 and 91.49 ms. Active playback took 80.21 and 89.27 ms. The all-output speed target is still open. Repeat the [paired benchmark](full-v094.md#node-latency) on the deployment hardware with a quiet machine and under concurrent traffic. Keep the same caller windows, threads, transport and outputs when comparing weight changes.

**Earlier measurements.** Full v0.9.3 measured 46.61 ms median for a Node pause request, compared with 46.63 ms for v0.9.2 and 41.90 ms for Smart Turn in the same run. Streaming VAD took 0.50 ms per 32 ms packet without playback and 0.70 ms with playback. These exclude queueing and the time needed to collect speech evidence.

**Previous runs.** Full v0.9.1 met the 25 ms median target on 13 December. On 14 December the paired Node run measured 42.4 ms for v0.9.2 and 40.4 ms for Smart Turn. Two simultaneous requests with two inference threads reduced eight-caller p95 from 319 to 280 ms compared with serial requests and four threads. Single-caller p95 rose from 42 to 48 ms. Parallel requests remain optional. Measure peak memory and first audible response separately. The [older single-thread results](repeated-v08.md) describe earlier experiments.

### What the public benchmark measures

The [LiveKit eot-bench table](https://github.com/livekit/eot-bench) reports different operating points. The first column asks how often a model cuts in under a 300 ms **average** latency budget. The second asks how long it waits when cut-ins are limited to 5%. Each uses its own settings.

| English model | False cut-offs at 300 ms ↓ | Wait at 5% ↓ | Evidence |
| --- | ---: | ---: | --- |
| Smart Turn v3.2 | 46.8% | 1,384 ms | Published benchmark |
| Cuewise v0.8 Full | 34.9% | 1,269 ms | Local INT8 reimplementation |
| Cuewise v0.8 Fast | 35.6% | 1,281 ms | Local INT8 reimplementation |
| LiveKit v1.1-mini | 25.6% | 1,124 ms | Published CPU reference |

The proposed target is to match or beat both mini figures. Full is 9.3 percentage points and 145 ms away on the current estimates. Our implementation scores Smart Turn at 46.7% and 1,370 ms. Confirm with the official evaluator and a pinned revision before publishing a ranking. The English benchmark and the Pipecat replay reuse recordings, so they do not provide two independent confirmations.

## Release sequence

Baseline checks apply throughout. Complete one phase before starting the next. A failed experiment leaves the previous model in place. A phase needs measured progress on its primary outcome and no regression on the protected comparisons. Keep any unverified candidate out of the default path.

| Phase | Work and evidence needed to advance |
| --- | --- |
| **0 · Establish a trustworthy baseline** | Preserve code, model hashes, data splits and settings. Regenerate legacy replays. Apply the Whisper-base rule above. Produce a report for each graph and exclude any checkpoint with overlapping training and validation calls. |
| **1 · Improve real turn timing** | Compare a Silero-based fixed silence wait, Smart Turn and Full with the same detector and audio. Test hosts that ask once separately from those that ask repeatedly. At matched cut-in rates, improve delay and the share handed off within 500 ms. Group errors by short replies, thinking pauses, numbers, accents, overlap and noise. Try a frozen encoder with a different pooling layer first. If needed, run a small labelled-data experiment and compare it with teacher supervision. Scale only when the improvement survives a speaker-disjoint check. |
| **2a · Caller speech and background noise** | Measure and reduce false VAD events before tuning interruptions. Protect quiet speech, short answers, existing turn timing and real interruptions. See the [foreground speech checks](#foreground-speech-checks). |
| **2b · Interruptions and echo** | Test genuine interruptions, acknowledgements and speakerphone echo with synchronized tracks. Use [TurnBench v2](https://turnbench.sesame.com/) alongside the runtime test. Track false stops, missed interruptions and time to yield. |
| **3 · Establish language coverage** | Start with English and Hindi. Add consented Hinglish conversations and evaluate code switches separately. Expand to the other 12 benchmark languages as audio becomes available. Publish results for each language and restrict claims to those tested. |
| **4 · Complete remaining skills** | Use partial transcripts for cancellable drafts and finalized timestamps for a separate recording branch. Measure time saved, wasted drafts, corrections and masking misses. Never send a draft, execute tools or play speech before confirmation. Verify sentence completion and provider hints. |
| **5 · Consolidate and benchmark** | Rebuild one Full model with every accepted edit. Check unchanged outputs, both client interfaces, CPU latency and packet backlog at the intended concurrency. |
| **6 · Demonstrate and release** | Run a pilot of at least 200 turns per stack in Pipecat and our engine. The mic console's [Agent mode](../examples/mic_console/README.md#how-an-agent-call-runs) runs live Pipecat calls in which the chosen Cuewise file makes every turn decision, and journals every read. Use paired shadow predictions on the same calls, then a controlled live comparison for actual audio timing. Report results by conversation. Reproduce the build from a clean checkout, review redistribution terms, prepare a model card and rollback instructions, and obtain approval before publication. |

**Proposed pilot decision.** Advance when the candidate breaks fewer turns than both baselines at matched mean handoff delay on each stack. Report p90 and first-audio latency, and require the share handed off within 500 ms to be within five percentage points of Smart Turn or better. The current v0.8 replay misses that last target. Treat 200 turns as a pilot size. If conversation-level uncertainty leaves the outcome unclear, collect more independent calls before claiming a win.

**Release scope.** Ship one Full graph once it passes the timing, accuracy and reproducibility checks. Keep experimental features opt-in and report exactly which languages and capabilities passed. Treat broad multilingual coverage as a separate milestone.

### Foreground speech checks

**Queued for Phase 2a, after turn timing.** Speech on a TV or in another room can activate a speech detector. The event that matters to an agent is the caller taking the floor. Keep the raw speech probability for diagnostics and check what triggers each downstream action.

1. Hand-label caller starts and ends, competing speech, non-speech sounds and playback on synchronized mic and speaker tracks. Include TV, another room, fans, typing, clicks, coughs, changing gain and initial digital silence. Pair them with quiet callers, short corrections and callers speaking over noise or playback. Separate speakers and rooms across fitting and verification.
2. Replay identical 32 ms packets while listening, waiting for a reply and playing speech. Compare the Full model alone with the browser room filter on and off. Report false starts per noise-only minute, premature ends per caller turn, missed starts and ends, and median and p95 onset and endpoint delay. Break out quiet speech and each noise source.
3. Trace each false event to any cancelled draft, lost reply, unintended response or playback stop. A background sound alone must never discard a pending answer or stop playback. Check for zero such failures on the fixed noise-only cases. Report counts and exposure time on new recordings.
4. Fit a small foreground speech projection using causal features already available in Full. Compare at the same caller recall. Keep an edit only if it reduces false events without worsening quiet speech recall, onset or endpoint timing, turn decisions or timely interruption detection. Keep the existing model if extra buffering or a higher volume threshold hides misses.

The [six simulated distant voices](room-filter.md) still produced two starts with the browser filter. That sample cannot establish reliability in real rooms. Unmatched events in the timing replay also need review before they can be called false alarms.

## Capability register

Run the same Full graph for all audio predictions. Use the transcript and recording helpers in the host for timing and revision information. See the [v0.9.7 scorecard](full-v097.md) for the current measurements. The table below includes historical checks.

| Capability | Current state | Next proof |
| --- | --- | --- |
| Voice activity detection | Full with per-call streaming events in Python and Node | Verify [foreground speech](#foreground-speech-checks) and the downstream actions caused by false starts and ends. |
| Turn end | Full uses finish confidence and silence. The continuation score remains informational for timing. | Check deadlines and cut-ins on real pauses with the hold disabled. |
| Interruption and backchannel | Full | Measure true interruptions lost and acknowledgements that wrongly stop playback. |
| Echo | Full with a direct playback check and corrected echo classifier | Test real speakerphones and double talk. Include reference alignment errors. |
| Language identification | Full v0.9.7 has 48 labels and optional shortlists. It identified 615/1,056 Indian phone clips and 173/1,200 multilingual conversation windows. | Keep automatic routing disabled until independently verified. Report per-language recall, out-of-list errors and abstention. |
| Noise | Full estimates noise | Test actual carriers, devices and noisy rooms in addition to codec and noise transformations. |
| Noise suppression | [Experimental spectral filter](room-filter.md) for outbound PCM in Python and Node | Compare quiet callers, transcription accuracy and other voices across real distances. Keep VAD and echo on synchronized input. |
| Provider hints | Host rules suggest silence and keyword settings | Check whether hints help digits and addresses. |
| Sentence completion | Full. 94.2% on an earlier set of 2,000 English clips | Check incomplete thoughts and natural pauses on calls. A complete sentence can be followed by another. |
| Request stability and reply reuse | Host supports speculative drafts and cancellation. No trained stability output in v0.9.4 | Label revisions, measure draft reuse and ensure a correction invalidates stale text. |
| Personal information masking and optional profanity bleeps | Buffered host helper with timed words and supplied sensitive spans | Test spoken numbers, names, addresses, late corrections and missing timestamps. Discard unreviewed audio. No guarantee of automatic PII removal. |
| Local audio masking before upload | [Second digit preview](digit-context.md) returns filtered PCM without external timestamps. Only 26/44 fresh digit sequences were fully muted. The console still sends original speech to ElevenLabs. | Protect whole sequences and reduce speech loss. Measure buffering and processing separately. Test unintended exposure through logs, retries and disconnects before any live integration. |
| Per-caller patience | Configurable rules. Prior adaptive trials showed no clear gain | Revisit only if error analysis identifies a consistent gap. |
| Hinglish and other Indian languages | No confirmed Hinglish call result | Test native speakers and switches within a turn before enabling language-specific behaviour. |
| Frustration inference | Deferred in the original plan and outside the confirmed core scope | Keep out of the release pending a separate product and privacy review. |

The proposed [recorded-call checks](../eval/recorded-gates.json) require English and Hindi recall of at least 80% each and echo recall of at least 80%, with false echo positives at most 1%. These are screening criteria. Five sessions or 100 negatives provide limited evidence for rare failures.

## Research and operating decisions

- **Keep the working weights.** Direct edits helped shorten the encoder window. The strongest passing blend improved mean validation score from 0.8927 to 0.8940 versus the best passing option without the phone vector. That alone cannot justify another broad merge search.
- **Correct the evidence before scaling.** Three historical folds contained all 1,174 clean Perit validation pause IDs. An echo checkpoint matched zero turn tensors. Discard those search entries. The revised harness checks overlap and compatibility, fingerprints caches and includes continuation holds in repeated-read search. On 67 sampled turn endings, deadlines over 1.5 seconds fell from 19 to zero. Check long pauses for new cut-ins.
- **Protect independent evidence.** Declare the primary metric, model hashes, split and stop rule before scoring. Log every test look. The ledger does not prevent repeated access. Keep a fresh set of speakers for confirmation. Estimate uncertainty by resampling conversations, not individual pauses.
- **Spend only against a specific failure.** Training is available as a method. The next checkpoint decision uses local data. Treat CANDOR, Easy Turn, IndicVoices and potential teachers as candidates for review. Verify actual access, allowed uses, storage and pilot costs before expanding. The old GPU estimates are unverified. No spending, uploads or publishing follow from this plan.
- **Track the release state accurately.** Commit `3bc8152` captured the initial v0.8 harness. The audit fixes and new tools were working-tree changes at this review. A local export, a public release and an official benchmark entry are separate milestones.

## Evidence and reproducibility

See the [v0.9.6 paired measurements](full-v096.json), [v0.9.5 transfer measurements](full-v095.json), [v0.9.4 measurements](full-v094.json), [v0.9.3 measurements](full-v093.json), [v0.9.2 measurements](full-v092.json), [timer audit](timer-audit.json), [harness guide](weight-space-harness.html), [measurement data and hashes](validation-2026-12-13.json), [runtime instructions](../README.md) and [latency evaluator](../eval/latency.py). The local records are `runs/pipecat-run-v0.8/test-final.json`, `runs/test-ledger.jsonl`, `runs/bodies-ladder/ladder.json`, `runs/ws-v7-final/merge.md`, `runs/skills-final/` and `runs/echo-v1/report.md`. Audio, checkpoints and run directories stay outside Git. The published comparison sources are [LiveKit’s benchmark](https://github.com/livekit/eot-bench), [its CPU model description](https://livekit.com/blog/turn-detector-v1-1) and [TurnBench’s evaluation notes](https://turnbench.sesame.com/).
