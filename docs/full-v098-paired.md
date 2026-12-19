# Full v0.9.8 paired development build

19 December 2026 · [Previous build](full-v098-development.md) · [Release checks](v1-release-plan.md)

Keep v0.9.7 as the local default. The new single eight-second ONNX graph retains all 11 outputs and 48 language codes. These development recordings influenced model selection. They provide regression checks. The independent evaluation remains unused.

## Interruption and echo

The [joint search](../training/model/wide_deadlines.py) solved linear corrections on training calls at 500 and 800 ms using existing hidden features. It selected both projections together, counting only the first stop across speech restarts. The [echo solve](../training/model/wide_pairs.py) used pairs with matching device and playback, one containing a caller. The [builder](../training/model/paired_build.py) applied both changes and the new language weights directly to the previous model. The supplied-onset interruption weights stayed unchanged.

| Device playback | v0.9.7 | Previous build | Paired build |
|---|---:|---:|---:|
| Timely stops / 120 interruptions | 60 | 61 | 61 |
| False stops / 310 acknowledgments | 22 | 22 | 20 |
| Mistimed stops / 120 interruptions | 9 | 9 | 9 |
| Echo detections / 1,413 device pairs | 1,112 | 1,124 | 1,129 |
| False echo flags / 1,413 pairs | 9 | 9 | 9 |
| Weakest group / 232 echoes | 168 | 169 | 171 |
| Separate overlapping-caller reads flagged / 333 | 8 | 9 | 9 |

The first three rows compare development replays. The [full client replay](../eval/paired_device.py) verified the new model on all 430 scenarios with 869 reads from 32 ms packets. Of 120 interruptions, 61 stopped on time, nine stopped at the wrong time and 50 never stopped. Of those 50, 34 reached an aligned read, 11 had only unaligned or late reads and five never reached a read. Median stop delay among timely stops was 791 ms from labeled onset. Twelve of the 20 false stops came at the 500 ms read. Keep automatic cancellation disabled during evaluation.

The device-pair echo estimates use three folds, leaving two device groups out of each solve. The export uses a refit across the development devices. The weakest group reached 73.7%, below the 80% minimum. Caller overlap still needs work.

## Language identification

The [language edit](../training/model/wide_accent.py) retained the original 82 columns and blended 10% of another training projection into the additional 24 columns, with a shared recording-style adjustment. No previously correct development label was lost against the previous experimental file. Against v0.9.7, 24 previously correct CommonLanguage labels and 20 augmented labels were lost despite the net gains.

| Correct labels | v0.9.7 | Previous build | Paired build |
|---|---:|---:|---:|
| CommonLanguage / 2,273 | 839 | 1,312 | 1,330 |
| Augmented / 1,518 | 219 | 396 | 397 |
| CommonLanguage English / 83 | 72 | 70 | 70 |
| CommonLanguage Tamil / 102 | 21 | 73 | 77 |
| CommonLanguage European subset / 1,660 | 530 | 865 | 878 |
| Additional short Indic clips / 437 | 255 | 255 | 255 |
| Additional short European clips / 830 | 473 | 473 | 473 |
| Indic phone check / 524 | 406 | 406 | 406 |

Tamil is the only language from the Indic group in this CommonLanguage slice. The [language audit](../eval/paired_audit.py) tested lists on the same short clips whose true label was covered. English, Hindi, Tamil, Telugu, Bengali, Marathi and Kannada together improved from 139 to 161 correct out of 232. English, Spanish, French, German, Italian and Portuguese improved from 149 to 171 out of 201. When the correct label was absent, the first list flagged 1,067 of 1,258 excluded clips and the second flagged 1,146 of 1,289. Use a list only where coverage is known.

## Runtime checks

[Client validation](../eval/paired_validation.py) matched 138 live reads and 36 supplied-onset reads to independent projections within 0.0001. All ten non-language outputs matched the previous build exactly on 24 pause checks. The Indic turn profile passed 12 checks.

Warm Node calls on Apple M2, four threads, raw echo enabled, 128 matched windows per round with reversed order. Times exclude the silence wait, transcription, generation and speech playback.

| Round | Full median / p95 | Smart Turn median / p95 |
|---|---:|---:|
| 1 | 18.945 / 22.658 ms | 18.386 / 22.739 ms |
| 2 | 19.905 / 24.715 ms | 19.825 / 24.355 ms |

Full won 64 of 128 calls in each round. An alternative CPU convolution layout matched every output bit on 144 windows but won only 63 of 128 calls per round. It stays outside this build.

## Local model and evidence

The [development graph](../runs/full-v098/paired-development/cuewise-full.onnx) has SHA-256 `6b7f0f226971747c34da1d5653281cbc6d40e59c86c897eb189b2aa3461adbf1`. The directory also contains `build.json`, `numeric.json`, `device.json`, `audit.json` and `raw-{0,1}.json`. These local artifacts require the development caches. The example below verifies the client interface with a tone.

```sh
export FULL_MODEL=runs/full-v098/paired-development/cuewise-full.onnx
LANGUAGES=en,hi,ta,te,bn,mr,kn TURN_PROFILE=indic node js/try-full.mjs --demo
```

The next priority is distinguishing the 34 missed aligned interruptions from brief acknowledgments, especially at 500 ms. Check the English losses and overlapping callers before committing to a release evaluation.
