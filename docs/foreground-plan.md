# Microphone gain and competing speech experiment

19 December 2026 · [Room filter](room-filter.md) · [Release plan](v1-release-plan.md)

The goal is to let a soft caller resume a turn without a faint voice in another room taking over. Use a stream of 512-sample packets at 16 kHz. Treat a speech start, enough evidence for a reply, and an actual cancellation as separate events.

## Protocol

The [fixture builder](../eval/foreground_cases.py) uses the existing FLEURS training cache only. A deterministic hash sort within each language gives disjoint source files for fit, selection, a later check and a stress test. Each source file provides both the reference and the new caller segment. A different file supplies competing speech. Unknown speakers can recur. The language projection has seen training speech. None of these counts is an independent release result.

A reference utterance plays for 1.536 seconds, followed by a 1.12 second pause. Test another utterance, a 10–16 dB softer utterance, a short 192–320 ms fragment, speech attenuated by 25–34 dB, a competing voice with simulated reflections and high-frequency rolloff attenuated by 18–27 dB, fan noise, a transient and quiet. The stress version lowers the reference by 4 dB and increases background noise. The control uses the first console room filter. Also report the unfiltered model.

Use 16 reference clips per language for solving the weights and four per language for selecting a setting. Each check has four separate reference clips per language across all 48 labels. Each reference can produce many trials. These are repeated conditions involving the same sources. Date and code identify local reports in `runs/full-v098/foreground`.

The [packet replay](../eval/foreground_probe.py) simulates a pending answer. For a new request to be eligible, the VAD must start and the filter must register at least four active packets since the end of the reference turn. This is an upper bound. Actual cancellations depend on recognition of words. Also record misses and first-start delay on speech. Do not infer a room distance or speaker identity from level alone.

## Selection and promotion

Use the direct, unfiltered microphone for interruption detection during playback. Retain all original outputs. Aim to reduce competing-speech eligibility with no drop in normal, soft or short caller eligibility versus the existing guard on the selection clips. Require separate evidence before changing the default. Check gains on different files after selection, including noisier rooms. If the independent source-file check regresses, keep the result as a diagnostic and document the trade-off. No threshold changes based on check results.

Avoid user audio, release evaluation files and provider calls. Keep all existing model builds, release settings and evaluation rules unchanged.
