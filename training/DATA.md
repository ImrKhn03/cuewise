# Cuewise v0 training data (milestone M1)

This folder turns public, commercially usable conversation corpora into labelled
decision points for the Cuewise turn-taking model. Everything here is reproducible
from the scripts; raw downloads and manifests live in `training/data/` (git-ignored).

## Sources and licences

| Source | Used for | Licence (checked 2026-12-06) | Commercial use | Where verified |
|---|---|---|---|---|
| AMI Meeting Corpus: manual annotations v1.6.2, automatic annotations v1.5.1, headset-mix audio | pause + overlap labels | CC BY 4.0 | Yes | [groups.inf.ed.ac.uk/ami/corpus/license.shtml](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml), `LICENCE.txt` inside the zip |
| ICSI Meeting Corpus: core NXT annotations v1.0, headset-mix audio | pause + overlap labels | CC BY 4.0 | Yes | [groups.inf.ed.ac.uk/ami/icsi/license.shtml](https://groups.inf.ed.ac.uk/ami/icsi/license.shtml), `LICENCE.txt` inside the zip |
| Pipecat Smart Turn data v3.2 (`pipecat-ai/smart-turn-data-v3.2-train`, `-test`) | end-of-turn clips (English only) | CC BY 4.0 (dataset card and HF licence tag; v3, v3.1 and v3.2 are all tagged `cc-by-4.0`) | Yes | Hugging Face API and README |

Excluded on purpose: Switchboard and Fisher (LDC licence), and research-only or
non-commercial sets (Buckeye, SpokenWOZ, IEMOCAP, MSP-Podcast). No customer
recordings are used.

**Residual licence notes.** The Smart Turn data includes TTS audio that Pipecat
generated with Google Chirp 3, Rime and Orpheus. Pipecat licenses the dataset under CC BY
4.0. The TTS providers' terms bind Pipecat as the generator, not downstream users, but
flag this for legal review before release. Smart Turn's background noise is CC0 from
freesound.org.

### Attribution text (CC BY 4.0 requires credit, a licence link, and a note of changes)

> This model was trained in part on data derived from:
> - the **AMI Meeting Corpus** (University of Edinburgh and the AMI Consortium),
>   https://groups.inf.ed.ac.uk/ami/corpus/, licensed under CC BY 4.0
>   (https://creativecommons.org/licenses/by/4.0/). Carletta et al., *The AMI Meeting
>   Corpus: A Pre-announcement*, MLMI 2005;
> - the **ICSI Meeting Corpus** (International Computer Science Institute), distributed
>   by the University of Edinburgh at https://groups.inf.ed.ac.uk/ami/icsi/, licensed
>   under CC BY 4.0. Janin et al., *The ICSI Meeting Corpus*, ICASSP 2003;
> - the **Smart Turn v3.2 datasets** by Pipecat (Daily), with audio contributed by
>   Liva AI, Midcentury and MundoAI, https://huggingface.co/pipecat-ai, licensed under
>   CC BY 4.0.
>
> Changes: audio was cut into 8-second windows and paired with turn-taking labels
> derived automatically from the corpora's word timings; AMI word timings were taken
> from the AMI automatic (ASR) annotations; Smart Turn data was filtered to English.

## Labels

All rules live in `labels.py` and are unit-tested in `tests/test_labels.py`.
Constants are at the top of that file.

**Talkspurts.** Each speaker's words are merged into talkspurts; gaps under
100 ms stay inside a talkspurt. A talkspurt is *backchannel-like* when it lasts at
most 1.0 s, has at most 4 words, and every token is in the backchannel lexicon
(yeah, mm-hmm, right, okay, I see, …; fillers "uh"/"um" are excluded).

**Taking the floor.** A speaker takes the floor by producing 0.5 s of
non-backchannel speech.

**Pause events.** Every gap of 100 ms or more between a speaker's talkspurts,
including the last one in the session. The decision point is the pause onset `t0`,
the end of the last word.

| Label | Positive when |
|---|---|
| `end_of_turn` | the same speaker does not resume before another speaker takes the floor (0.5 s of non-backchannel speech after `t0`), or never resumes |
| `will_continue` | the same speaker resumes within 1.0 s of `t0` |

The two are separate heads and can both be true (another speaker cuts in and the
first speaker comes back within a second).

**Overlap events.** A speaker B starts talking while another speaker S is inside a
non-backchannel talkspurt that began at least 0.5 s earlier. The decision point is
0.5 s after B's onset. This horizon is fixed, so the length of the window never
gives away the class.

| `overlap_class` | When |
|---|---|
| `barge_in` | floor change: S's talkspurt ends while B is still talking, and B takes the floor before S resumes (looking up to 2 s ahead) |
| `backchannel` | no floor change, and B's talkspurt lasts at most 1.0 s |
| `overlap_other` | no floor change, and B talks longer than 1.0 s (side talk, failed grabs) |
| `echo` | synthetic data only: the agent's own voice leaking into the caller channel |

**Causality.** Labels look ahead, because they are targets. Inputs never do: every
example references `audio_start = max(0, t - 8 s)` and `audio_end = t`, where
`t = decision_time`, plus `text_context` (that speaker's words in talkspurts that
ended inside the window). For pause events, appending up to 100 ms of audio after
`t0` is still causal, since every labelled pause is at least that long. A property
test checks that no resumption falls inside that margin.

**Uncertain annotation.** Some spans are unknown: untimed words, ASR deletions,
untranscribable `<gap>`s, and ASR insertions that no other speaker explains. For
each pause, a label is computed twice, once treating those spans as silence and
once as speech, each time in the direction that could flip it. If the two disagree,
the label is `null` (mask it in the loss). The pause is dropped when both labels
are `null`, or when the speaker's own uncertain span or vocal sound (laugh, cough)
touches the first 100 ms of the pause. Overlap events are dropped if either
speaker is uncertain during them.

### Recommended filters

* `end_of_turn` / `will_continue` training: use `self_bc_like == false` and
  `onset_in_overlap == false` (the **clean** columns below). Other pauses follow a
  backchannel or an overlap; in a call these would happen while the agent was
  talking.
* Long holds: `pause_s` is stored. Meetings contain long silences where nobody takes
  the floor (median AMI pause 1.3 s, 90th percentile 15 s). Consider capping or
  re-labelling holds longer than about 3 s, which a voice agent would answer anyway.
* `floor_after_s`, `floor_taker`, `onset`, `offset_s`, `incumbent_left_s` and
  `lexical_bc` are kept so thresholds can be changed without re-parsing.

## How each corpus is processed

**AMI** (`prepare_ami.py`). The manual word times run back to back inside each
transcript segment: 91.5% of consecutive word pairs have a gap of exactly 0, and
there are no gaps between 0.1 and 0.5 s, so short pauses are invisible. Timings are
therefore taken from the AMI ASR system (`ASR_AS_CTM_v1.0_feb07`, which marks
silences) and mapped onto the manual words through the published sclite alignment
(640k correct and 219k substituted words timed, 83k deletions left untimed). Text
and the backchannel lexicon always use the manual transcript. 23 speaker files have
no alignment; their speech becomes uncertain, bounded by its segments.
*Limitation:* the ASR timings still under-represent pauses of 100–300 ms (AMI
10th-percentile pause 0.41 s vs 0.16 s for ICSI).

**ICSI** (`prepare_icsi.py`). Forced-alignment word times with realistic gaps. About
7% of words are untimed or half-timed. Half-timed words borrow the edge of the
adjacent word. Untimed words become uncertain spans bounded by their transcript
segment.

**Smart Turn** (`prepare_smart_turn.py`). Shards mix 23 languages, so each ~500 MB
shard is streamed, filtered to `language == "eng"`, and deleted.
`endpoint_bool` → `end_of_turn`; the other heads are `null`. Test is Pipecat's own
test set; val is a 5% hash of clip ids. Speakers are unknown, so val may share
voices with train.

## Splits (by session, speaker-disjoint)

* **AMI** uses the official *Full-corpus-ASR* partition: dev → val, eval → test. One
  training meeting (0.56 h) shares a speaker with val/test and is dropped.
  `corpus.check_speaker_disjoint` verifies the result.
* **ICSI.** The same researchers attend almost every meeting, so the corpus forms one
  connected session–speaker graph. The splitter searches speaker → split
  assignments, keeping as many hours as possible near the targets. The only group it
  can split off cleanly is the EDU meetings (`Bed*`), which become **test**. ICSI has
  no val split (use AMI val), and 4 sessions (3.7 h) that mix EDU and other speakers
  are dropped.

An independent check of the written manifests finds 0 speakers and 0 sessions in
more than one split, 0 duplicate ids, and 0 windows that end anywhere other than
the decision point.

## Counts per split

`+ / − / masked` are positive, negative and `null` labels. *Clean* pauses exclude
backchannel-like and overlap-onset talkspurts. Rates are over labelled (non-null)
examples.

### AMI (official partition; dropped: 1 session / 0.56 h; dropped events: 34,391 pauses uncertain, 485 vocal-sound, 7,236 overlaps uncertain)

| Split | Sessions | Speakers | Hours | Pauses | end_of_turn + / − / masked | will_continue + / − / masked | Clean pauses | Clean EOT + (rate) | Clean WC + (rate) | Overlaps | backchannel | barge_in | overlap_other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 136 | 152 | 79.08 | 102,657 | 43,270 / 55,684 / 3,703 | 43,994 / 57,695 / 968 | 70,461 | 20,872 (31%) | 35,910 (52%) | 12,092 | 6,342 (52%) | 4,720 (39%) | 1,030 (9%) |
| val | 18 | 21 | 9.58 | 11,902 | 5,723 / 5,748 / 431 | 4,585 / 7,215 / 102 | 7,695 | 2,764 (37%) | 3,534 (46%) | 1,835 | 868 (47%) | 761 (41%) | 206 (11%) |
| test | 16 | 16 | 8.18 | 10,992 | 4,514 / 6,076 / 402 | 4,638 / 6,248 / 106 | 7,250 | 1,867 (27%) | 3,729 (52%) | 1,403 | 781 (56%) | 486 (35%) | 136 (10%) |

### ICSI (automatic split; dropped: 4 sessions / 3.7 h; dropped events: 384 pauses, 169 overlaps uncertain)

| Split | Sessions | Speakers | Hours | Pauses | end_of_turn + / − / masked | will_continue + / − / masked | Clean pauses | Clean EOT + (rate) | Clean WC + (rate) | Overlaps | backchannel | barge_in | overlap_other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 60 | 45 | 56.13 | 126,347 | 37,560 / 88,506 / 281 | 80,748 / 45,575 / 24 | 88,068 | 13,423 (15%) | 66,898 (76%) | 15,747 | 10,595 (67%) | 4,069 (26%) | 1,083 (7%) |
| val | 0 | – | – | – | – | – | – | – | – | – | – | – | – |
| test | 11 | 12 | 10.75 | 22,283 | 5,837 / 16,397 / 49 | 14,159 / 8,121 / 3 | 16,589 | 2,303 (14%) | 12,210 (74%) | 2,019 | 1,415 (70%) | 495 (25%) | 109 (5%) |

**Totals:** 274,181 pause events (196,059 clean) and 33,096 overlap events over 164 h.

**Class balance.** In ICSI, `will_continue` is the majority class among clean pauses
(74–76%): its forced alignment catches short within-turn pauses. In AMI it is about
50%, because the ASR timings miss many short pauses. Clean `end_of_turn` is 14–37%.
Weight the classes or calibrate per corpus. Among overlaps, backchannels dominate
(47–70%) and barge-ins are 25–41%.

## Audio

Manifests reference the headset-mix signal through `audio_path` (relative to
`training/data/`; `audio_kind = "headset_mix"`): AMI `{meeting}.Mix-Headset`, ICSI
`{meeting}.interaction`, 16 kHz mono, stored as `.flac` by default (`--audio-format wav`
writes `.wav` paths instead). AMI records name the speaker's own headset file in
`ihm_source`; `ihm_path` is set only when that file exists on disk, which is not yet the
case for any of them. The
headset mix contains every participant, so a pause window also holds the other
speakers' backchannels and turns. That is closer to a caller channel with echo than
to a clean caller channel.

**Checked on samples** (the first 10.4 min of AMI `TS3003a` and 19.8 min of ICSI
`Bed005`, both test meetings):

| Check | AMI | ICSI |
|---|---|---|
| Format | 16 kHz, mono, 16-bit | 16 kHz, mono, 16-bit |
| Best annotation→audio lag (±1 s search, 20 ms frames) | −20 ms | −20 ms |
| Median energy, annotated speech vs annotated silence | −48 vs −74 dB | −24 vs −47 dB |
| Isolated pauses whose first 100 ms is >6 dB quieter than the 200 ms before | 95% | 70% (the mix has more crosstalk) |
| FLAC size as a share of WAV | 31% | 49% |

**Audio on disk now (checked 2026-12-12): evaluation splits only.** All headset-mix
audio was downloaded on 2026-12-06: 170 AMI meetings (99.4 h, 4.5 GB FLAC) and all 75
ICSI meetings (71.7 h, 3.8 GB FLAC), every file verified. On 2026-12-08 the training
audio was deleted to free disk. What remains:

| Manifest | Meetings with audio | Rows with audio |
|---|---|---|
| AMI train | 0 / 135 | 0 / 114,749 |
| AMI val | 18 / 18 | 13,737 / 13,737 |
| AMI test | 15 / 15 | 12,395 / 12,395 |
| ICSI train | 0 / 60 | 0 / 142,094 |
| ICSI test | 11 / 11 | 24,302 / 24,302 |

To restore the training audio (~8 GB of FLAC, about 40 minutes), rerun
`hf_mirror_fetch.py` below; it skips files already present. The only AMI meeting the
splits never use is IB4005, dropped for speaker overlap.

The Edinburgh server gave about 200 KB/s with intermittent HTTP 503s (1–2 days for
the set), so the audio came from Hugging Face mirrors, both CC BY 4.0 and not gated:

| Corpus | Mirror | Verified against Edinburgh | Time |
|---|---|---|---|
| AMI | `diarizers-community/ami`, config `ihm` (25 parquet shards, 10.3 GB; one row per meeting holding the full `Mix-Headset.wav`) | each shard's SHA-256 matches the published LFS id; EN2002a–d and ES2004a are sample-identical to the Edinburgh downloads | 24 min |
| ICSI | `aaronyee/icsi-meeting-corpus`, `Signals/<m>/<m>.interaction.wav` | Bed006 sample-identical over the whole meeting; the first 38 MB of Bed005 byte-identical, header included | 18 min at 7.2–7.7 MB/s (4 files at once, 0 errors) |

Every FLAC write is checked to round-trip losslessly. To reproduce:

```bash
.venv/bin/python -u hf_mirror_fetch.py --verify-icsi --ami --icsi --parallel 4
```

The Edinburgh route still works and resumes (`prepare_ami.py --audio all`, or
`parallel_fetch.py` for several files at once with self-tuning concurrency), but it is
about 30x slower.

**Own-headset tracks** (AMI `ihm_source`) are not part of that download. They are
678 tracks over the 170 kept meetings: about 46 GB to fetch and about 14.4 GB as FLAC
(31%, measured on one track). That is roughly 4–5 days from Edinburgh; check whether a Hugging Face mirror carries them first.

**Smart Turn:** 1 of 83 train shards has been imported as a check (804 English clips,
377 end-of-turn, 265 synthetic; 137 MB kept of a 497 MB shard). The full train+test
pass streams about 46 GB and keeps about 12.5 GB of English, so it needs
`--max-download-gb 50` and more free disk than this machine has.

## Synthetic dialogues (stub)

`synth_dialogues.py` defines the pipeline without making any paid call:

1. An LLM writes task-oriented calls as JSON: turns split into chunks, the pause
   after each chunk, fillers, listener backchannels and caller barge-ins.
   `TemplateScriptWriter` is an offline stand-in; `ClaudeScriptWriter` documents the
   intended Message Batches call and raises `NotImplementedError`.
2. `plan_timeline` places the chunks on a two-channel clock with controlled pause and
   gap distributions, overlaps, barge-ins that cut the agent off, and echo (agent
   audio delayed 30–250 ms and attenuated 10–30 dB in the caller channel).
3. `label_timeline` labels the caller channel with the same `labels.py` rules, plus
   `echo` events.
4. `TTSBackend` is an interface only. With real audio, the timeline should be rebuilt
   from the actual clip durations.

`--dry-run --n 50` writes scripts, timelines and labels to `data/synth/dry_run.jsonl`.
`--estimate --hours 50` prints the cost model.

### Estimated cost for ~50 hours (1,000 calls of 3 minutes)

Assumptions: 150 spoken words per minute for 80% of the time (360k words, 2.36M
characters including a 15% retry allowance); 2.6 script tokens per word for JSON and
pause markup; 1.8k prompt tokens and 0.8k thinking tokens per call. That totals
**2.07M input and 2.0M output tokens**.

| Script LLM | Standard | Message Batches (−50%) |
|---|---|---|
| Claude Opus 5.5 ($4 / $20 per MTok) | $48 | **$24** |
| Claude Sonnet 5.5 ($2 / $10) | $24 | $12 |
| Claude Haiku 5.5 ($0.10 / $0.50) | $1.2 | $0.6 |

| TTS (2.36M characters) | Cost |
|---|---|
| Local open-weights TTS (e.g. Kokoro-82M Apache-2.0, Piper MIT) | **$0** in fees; roughly 5–15 CPU-hours |
| OpenAI tts-1 (~$15 / 1M chars) | ~$35 |
| Google Chirp 3 HD / OpenAI tts-1-hd (~$30 / 1M chars) | ~$71 |
| ElevenLabs API (~$0.18 / 1k chars, mid tier) | ~$425 |

Claude prices come from the Claude API reference (cached 2026-11-03). TTS prices are
list prices as last known and must be re-checked before buying.

**Recommendation:** Opus 5.5 scripts via Batches (about $24) plus local open-weights
TTS, so about **$25 in total**. Local TTS also avoids provider terms that restrict
training models on generated audio. Use several engines and voices for speaker
variety, and add telephone-band and codec augmentation.

## Reproduce

```bash
cd training
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python pytest pyarrow
# annotations (~115 MB of zips) into data/ami/annotations and data/icsi/annotations, see script docstrings
.venv/bin/python prepare_ami.py
.venv/bin/python prepare_icsi.py
.venv/bin/python -m pytest
```

Homebrew Python 3.14 on this machine ships a broken `pyexpat`, so use the uv-managed
3.13 above.

**12 Dec 2026, disk:** `data/smart_turn_others/` (2.8 GB, the 21-language sample: 19,410 train + 982 val clips) was
deleted to free disk; its manifests remain. Restore with `prepare_smart_turn.py --others-share <s>` (clips are sampled
by a hash of their id, so the same share gives the same clips; check the counts in its stats.json match).
