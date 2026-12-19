# Cuewise Full v0.9.7

**17 December 2026 · Evaluation only.** This build runs locally with eight seconds of audio, 11 outputs and 48 language labels. It still misses interruptions and can mistake an acknowledgment for a request to stop. Keep the host's automatic cancellation off. The checkout default is unchanged.

[Run the example](live-quickstart.md) · [Read the measurements](full-v097.json) · [Roadmap](roadmap.md)

## Does it reply at the right time?

On 54 held conversations, the answer depends on what you compare. The two sets below use 40 labeled pauses per call. Lower is better in both numeric columns. Delay is measured from the end of speech and includes the 1,500 ms fallback for missed replies. These are simulated reply deadlines, excluding inference time and downstream speech generation.

| Calls and policy | Premature replies during unfinished pauses | Mean delay on finished turns |
|---|---:|---:|
| 30 multilingual · Full | 442 / 718 | 576 ms |
| Smart Turn v3.2, one read | 479 / 718 | 723 ms |
| Smart Turn v3.2, repeated | 519 / 718 | 588 ms |
| Plain timer matched to Full | 461 / 718 | 576 ms |
| Plain 800 ms timer | 337 / 718 | 812 ms |
| 24 English · Full | 276 / 646 | 646 ms |
| Smart Turn v3.2, one read | 372 / 646 | 622 ms |
| Smart Turn v3.2, repeated | 411 / 646 | 520 ms |
| Plain timer matched to Full | 303 / 646 | 645 ms |
| Plain 800 ms timer | 240 / 646 | 809 ms |

The matched timer is a diagnostic control chosen using the observed delay. The 95% intervals for Full's change in early replies versus that timer include zero on both sets. On English calls, Full traded 23 ms of mean delay for 96 fewer early replies versus one Smart Turn read. For Hindi alone Full cut in 162 times against 161 for a single Smart Turn read, with mean delay 579 versus 797 ms. These [DataHive conversations](https://huggingface.co/datasets/datahiveai/multilingual-conversations-sample) have automatic activity and role labels. They do not establish a universal speed or accuracy lead.

## How much time does each request take?

These are Apple M2 measurements with Node, one warm Python worker per model, four CPU threads, 128 matched windows and reversed request order in the second trial. Both graphs received the same microphone audio. Full returned all 11 fields including raw echo. macOS background indexing and media analysis remained active. Absolute timings varied across trials.

| Raw pause request | Full median / p95 | Smart Turn median / p95 | Full faster on |
|---|---:|---:|---:|
| First run | 25.135 / 32.741 ms | 24.958 / 33.074 ms | 62 / 128 |
| Reverse order | 32.448 / 40.356 ms | 32.003 / 40.373 ms | 63 / 128 |

**The speed requirement failed.** The p95 differences were small and Full lost both medians. The shortcut that omits the silent-reference diagnostic lowered both medians relative to Smart Turn on its own paired runs. It also missed one p95 target. The 800 ms playback request was roughly 5 ms slower than v0.9.6 in both rounds.

On a single shared Full worker, simultaneous requests queued. The first and second rounds measured p95 of 55 and 56 ms with one caller, 183 and 184 ms with four, and 351 and 342 ms with eight. These bursts represent requests arriving together. VAD packets, network delay and the speech synthesizer have separate costs.

**Real-time packet replay.** Node received 2,654 synchronized 32 ms packets from 32 recorded English and Hindi cases at wall-clock speed. All 60 scheduled decisions matched the offline Python results exactly. The VAD-only packet median was 2.76 ms and p95 was 4.91 ms. Full decision packets took 49.10 ms at the median and 54.73 ms at p95. All 60 took longer than one packet. There were 9 timely stops out of 16 interruptions and two unwanted stops on 16 acknowledgments. The median observed stop was 762 ms from labeled onset for those nine successes. This small balanced replay uses existing cases. A new microphone, room or real service could behave differently.

## When does it stop speaking?

Both models received synchronized microphone and speaker audio in 32 ms packets. The v0.9.6 comparison uses the earlier detector with the same decision clock. Each speech start schedules reads 500 and 800 ms after the estimated onset. Only the first stop counts. The comparison below gives all genuine interruption opportunities in the denominator, including missed speech starts.

| Live replay | Correct stops v0.9.6 → v0.9.7 | Unwanted stops on acknowledgments v0.9.6 → v0.9.7 |
|---|---:|---:|
| Multilingual, simulated playback | 9 → 76 / 166 | 16 → 23 / 325 |
| Multilingual, partner playback | 1 → 80 / 166 | 21 → 26 / 325 |
| Multilingual, device mixture | 18 → 68 / 166 | 21 → 29 / 325 |
| English, simulated playback | 3 → 41 / 104 | 23 → 28 / 324 |
| English, partner playback | 1 → 47 / 104 | 23 → 20 / 324 |
| English, device mixture | 7 → 32 / 104 | 27 → 25 / 324 |
| Scripted English, [IHBench](https://huggingface.co/datasets/bosonai/IHBench) | 5 → 100 / 287 | 28 → 3 / 60 |

The three playback conditions reuse the same turns. Do not add their counts. A correct stop requires estimated onset within −150 to +350 ms of the label and an emitted packet within 0 to 1,000 ms. The detailed report also counts stops outside that window. With the correct onset supplied, the scripted set fell from 165 to 137 correct stops and false stops fell from 22 to 6. Some of the live gain comes from detecting starts.

## Can it tell room echo from another speaker?

The [Microsoft AEC recordings](https://github.com/microsoft/AEC-Challenge) are paired with a second copy containing added caller speech. The primary set improved from 210 to 244 of 300 playback detections. Mistaken echo flags on the added caller fell from 15 to 4 of 300. **4 / 300 is 1.33%, above the 1% limit.** Supplemental sets reached 793 / 968 with 3 / 968 false flags. One of them detected 319 / 401, below 80%. On 40 unmodified playback-only recordings, automatic stop suggestions dropped from 15 to 0. A genuine double-talk recording has no unambiguous label for whether a caller wants the floor.

## How well do the language weights work?

The graph combines a 48-way language projection with the existing encoder. Every one of 5,584 language vectors matched the staged projection exactly. All ten other outputs matched in 1,510 spot checks without playback. Matching computation does not establish accuracy.

| Evaluation | v0.9.6 | v0.9.7 |
|---|---:|---:|
| Original 23 labels, whole [FLEURS](https://huggingface.co/datasets/google/fleurs) clips | 352 / 552 | 454 / 552 |
| Original 23 labels, three seconds | 133 / 552 | 279 / 552 |
| New 25 labels, whole / three seconds | Unavailable | 272 / 600 and 171 / 600 |
| English, all protected evaluation views | 174 / 176 | 172 / 176 |
| Hindi, all protected evaluation views | 8 / 144 | 88 / 144 |
| [Indian phone speech](https://huggingface.co/datasets/adimyth/indic-smart-turn-data), 11 languages | 54 / 1,056 | 615 / 1,056 |
| Multilingual conversation windows | 73 / 1,200 | 173 / 1,200 |

The 25 new labels missed both targets of 420 and 330. For the 192 phone clips in Hindi or Tamil, an English, Hindi and Tamil shortlist improved 129 correct to 173. The other **864 phone clips were outside that list**. Keep an unrestricted result available for callers who switch language. The additional languages do not imply that each feature works equally well in each language.

**Optional Indic turn profile.** At a common 0.5 threshold on 195 speaker IDs, Smart Turn caught 538 / 752 endings and replied early on 127 / 304. The general profile got 433 and 75. The Indic profile got 555 and 72. At the actual 200 ms action threshold, the Indic profile sent 436 correct and 40 early replies against 69 and 7 for general. These are automatically labeled clips. Select the profile explicitly.

On a separate 2,287-clip sample of the [Pipecat training corpus](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train), Full recognized 2,238 languages versus 2,225 before. Full caught 1,120 of 1,165 endings with 80 early decisions compared with Smart Turn's 1,128 and 70. This in-domain audit can overlap upstream model training. It cannot establish independent accuracy.

## What changed in the file?

The build packed the attention projections, wrote new language and room-echo coefficients, projected the Indic turn head into the shared encoder and reused the Pipecat intent layers for early and late interruptions. It has one ONNX file of 19,578,719 bytes. The runtime includes PCM processing, the VAD clock and host policy. The language inventory, clock and decision rules were frozen before these checks.

Model SHA-256 is `678e3c6172ce425062851a45242202985ee360fed836ad918b6d58e4ee561f76`.

## Next decisions

1. Reduce time spent on a full decision packet and repeat both orders of the Node benchmark. The current graph lost both median comparisons with Smart Turn.
2. Compare candidate weights on development calls only. Prefer more correct stops with no increase in false or mistimed stops. Improve device echo and short multilingual speech in parallel.
3. Freeze the selected file, replay new recordings once, report failures by language and device, and keep the previous default if a required check fails.

The [source and license notices](../NOTICE) identify the offline models and audio sources. No recorded speech is distributed with the build.
