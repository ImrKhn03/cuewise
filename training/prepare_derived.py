"""Derived sets made from manifests and audio already on disk (no downloads).

    .venv-train/bin/python prepare_derived.py floor     # overlap events at several reaction times
    .venv-train/bin/python prepare_derived.py phone     # validation audio through a landline and through real codecs
    .venv-train/bin/python prepare_derived.py silence   # pause events read a little into the silence
    .venv-train/bin/python prepare_derived.py confirmed # Open Yap overlaps whose label its transcript confirms
    .venv-train/bin/python prepare_derived.py rate      # Open Yap pauses with the speaker's speaking rate
    .venv-train/bin/python prepare_derived.py sample --sets a,b --share 0.3 --out name   # a random share of sets, as one set
    .venv-train/bin/python prepare_derived.py echo      # moments for the echo skill, with both sides of the call
    .venv-train/bin/python prepare_derived.py holdout --sets a --out a_held   # half of a set's validation speakers become a test split

floor: `labels.py` puts one decision point 0.5 s after an overlap starts. A voice agent hears the caller all the
time, so the floor head is also read earlier and later than that. Each overlap of the two-party call sets becomes
one example per reaction time in FLOOR_OFFSETS_S, with the same label and a window that ends at onset + offset.
Writes manifests/floor_dense/{train,val}.jsonl.

phone: validation only. `<set>_phone` plays each clip through the simulated landline (`model.augment.landline`).
`<set>_<codec>` reads audio that went through a real codec with ffmpeg and back to 16 kHz. Training never uses
these codecs (its phone lines are simulated in `model.augment.phone_line`), so these sets test whether a phone
skill carries over to real speech coding. Writes <set>/audio_<codec>/ and manifests/<set>_<codec>/val.jsonl.

silence: `labels.py` puts a pause's decision point where the speech stops. A voice agent decides later: its voice
activity detector first waits for some silence (0.2 s is usual, and it is where LiveKit's eot-bench scores a
model), and pauses shorter than that are never decided at all. Each pause of the call sets is read again
`delay` seconds into its silence, when the speaker is still silent then. end_of_turn stays; will_continue becomes
"resumes within 1 s of this later moment". Overlap events are copied unchanged.
Writes manifests/<set>_silence/train.jsonl (delays TRAIN_SILENCE_S) and val.jsonl (VAL_SILENCE_S only).
`--suffix ladder --delays 0.2,0.5,0.8,1.2,1.6,2 --val-delays 0.2,0.5,0.8,1.2,1.6,2` writes <set>_ladder instead: an
agent that keeps listening reads the model again and again while the silence grows, so the model is also shown
those later moments. A set with a test split gets a test.jsonl too (the validation delays, never cut to a sample).

confirmed: the two-person sets have no transcripts, so an overlap is labelled from voice activity alone: short and
over the other speaker is a backchannel, taking the floor is a barge-in. Open Yap ships word timings, which
show what was said: about 85% of its barge-in labels hold real content and about 76% of its backchannel labels
are backchannel words or no words at all (a laugh, a breath). manifests/open_yap_floor keeps only those, read at
FLOOR_OFFSETS_S, with what was said in `said`: a check set with clean labels, and cleaner training examples.

rate: the speaking-rate skill needs a true rate per clip. Open Yap's word timings give one: the syllables spoken
in the clip, divided by the time spent speaking them. manifests/open_yap_rate holds the pauses that have enough
speech in their clip, with `speaking_rate` in syllables a second.

sample: a short run (a repair run that brings back what a long run wore away) cannot read every call example.
manifests/<out>/train.jsonl holds the same random share of each set's training rows (chosen by the row's id, so the
choice is the same every time); val.jsonl is not written, the sets' own validation files stay the check.

echo: on a speakerphone the agent's own voice comes back through the caller's microphone, and a model that hears
only that microphone takes it for the caller. The echo skill also hears what the agent is saying. manifests/echo
holds three kinds of moment from the two-person calls, each with the caller's track (`audio_path`) and the other
side's track (`agent_path`, which stands in for the agent): "agent_alone" (the other side is talking and the
caller has made no sound for 1.5 s: with the agent's voice mixed into the caller's track this is an echo, and
nothing else), "double_talk" (the caller starts to speak over the other side: a backchannel or an interruption)
and "caller_alone" (the caller is talking). The echo itself is made when a clip is read (`model.echo`).

holdout: a set whose recordings all went to train and val has nothing left to test on. manifests/<out> is the same
set with its validation speakers divided in two: val.jsonl keeps one half and test.jsonl takes the other, which
is then left alone until a build is adopted. Recordings that share a speaker stay on the same side. train.jsonl
is a link to the set's own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from corpus import DATA_DIR
from labels import CONTEXT_S, OVERLAP_DECISION_S, WILL_CONTINUE_S, is_backchannel_text

RATE = 16_000
CALL_SETS = ("perit", "otospeech_task")
FLOOR_OFFSETS_S = (0.3, OVERLAP_DECISION_S, 0.8, 1.2)
TRAIN_SILENCE_S, VAL_SILENCE_S = (0.2, 0.5), 0.2
STILL_SILENT_MARGIN_S = 0.03  # the speaker must stay silent this long past the later decision point
VAL_CAP = 2500  # rows in a silence validation set; the sets made before this cap are all smaller
# codec -> (file suffix, ffmpeg arguments to encode, ffmpeg arguments to read the coded file). Both are 8 kHz speech
# codecs of kinds used on real calls: G.723.1 is a low-bitrate CELP codec (the family of GSM, AMR and G.729);
# Opus in narrowband is common in VoIP.
CODECS = {"g723": (".g723", ["-c:a", "g723_1", "-b:a", "6300", "-f", "g723_1"], ["-f", "g723_1"]),
          "opus8k": (".ogg", ["-c:a", "libopus", "-b:a", "8k", "-application", "voip", "-f", "ogg"], [])}
PATH_KEYS = ("audio_path", "ihm_path", "ihm_source")


def rows(path: Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


# --- floor ---------------------------------------------------------------------------------------------------------

def dense(record: dict, offsets: tuple[float, ...] = FLOOR_OFFSETS_S) -> list[dict]:
    """One overlap event at each reaction time: the same label, the window ends `offset` seconds after the onset."""
    out = []
    for offset in offsets:
        end = round(record["onset"] + offset, 3)
        out.append({**record, "id": f"{record['id']}+{offset:g}", "decision_time": end, "audio_end": end,
                    "audio_start": round(end - CONTEXT_S, 3), "reaction_s": offset})
    return out


def floor_sets(manifests: Path, sets: tuple[str, ...] = CALL_SETS, out: str = "floor_dense") -> dict[str, int]:
    counts = {}
    for split in ("train", "val"):
        records = [d for name in sets for r in rows(manifests / name / f"{split}.jsonl") if r["event"] == "overlap"
                   for d in dense(r)]
        write(manifests / out / f"{split}.jsonl", records)
        counts[split] = len(records)
    return counts


# --- confirmed -----------------------------------------------------------------------------------------------------

# Open Yap's spellings, and short yes/no answers, which a listener also gives without wanting the floor.
ALSO_BACKCHANNEL = {"mhmm": "mhm", "mmhmm": "mhm", "uh-uh": "mhm", "nuh-uh": "mhm", "yea": "yeah", "no": "yeah", "nope": "yeah",
                    "nah": "yeah", "gotcha": "okay", "haha": "oh"}
SAID_MARGIN_S, CONTENT_WORDS = 0.25, 3


def said(words: list[str]) -> str:
    """What an overlapping stretch of speech holds: "nothing", "backchannel", "content" (3 words or more) or "short"."""
    tokens = [w.lower().strip(".,!?;:\"'") for w in words]
    tokens = [ALSO_BACKCHANNEL.get(t, t) for t in tokens if t]
    if not tokens:
        return "nothing"
    if is_backchannel_text(tokens):
        return "backchannel"
    return "content" if len(tokens) >= CONTENT_WORDS else "short"


def confirms(label: str, what: str) -> bool:
    return (label == "backchannel" and what in ("backchannel", "nothing")) or (label == "barge_in" and what == "content")


def confirmed_sets(manifests: Path, data_dir: Path, name: str = "open_yap") -> dict[str, int]:
    transcripts: dict[str, dict[str, list[dict]]] = {}
    counts: dict[str, int] = {}
    for split in ("train", "val"):
        out = []
        for r in rows(manifests / name / f"{split}.jsonl"):
            if r["event"] != "overlap":
                continue
            if r["session"] not in transcripts:
                session = json.loads((data_dir / name / "sessions" / f"{r['session']}.json").read_text())["transcripts"]
                transcripts[r["session"]] = {key.upper(): session[key]["words"] for key in ("a", "b")}
            start, end = r["onset"] - SAID_MARGIN_S, r["onset"] + r["offset_s"] + SAID_MARGIN_S
            what = said([w["word"] for w in transcripts[r["session"]][r["speaker"]] if start <= (w["start"] + w["end"]) / 2 <= end])
            counts[f"{split}/{r['overlap_class']}/{what}"] = counts.get(f"{split}/{r['overlap_class']}/{what}", 0) + 1
            if confirms(r["overlap_class"], what):
                out += dense({**r, "said": what})
        write(manifests / f"{name}_floor" / f"{split}.jsonl", out)
        counts[f"{split}/written"] = len(out)
    return counts


# --- rate ----------------------------------------------------------------------------------------------------------

RATE_MIN_WORDS, RATE_MIN_SPEECH_S = 5, 1.5


def syllables(word: str) -> int:
    """A rough count: one per group of vowels (a final silent e is not counted), at least one."""
    letters = re.sub(r"[^a-z]", "", word.lower())
    groups = len(re.findall(r"[aeiouy]+", letters))
    return max(1, groups - (letters.endswith("e") and not letters.endswith("le") and groups > 1))


def speaking_rate(words: list[dict], start: float, end: float) -> float | None:
    """Syllables a second over the words inside [start, end]. A transcript stretches a word's end over the pause
    that follows it, so each word counts for at most 0.3 s plus 0.2 s a syllable. None without enough speech."""
    inside = [w for w in words if w["start"] >= start and w["end"] <= end]
    counts = [syllables(w["word"]) for w in inside]
    spoken = sum(min(w["end"] - w["start"], 0.3 + 0.2 * n) for w, n in zip(inside, counts))
    if len(inside) < RATE_MIN_WORDS or spoken < RATE_MIN_SPEECH_S:
        return None
    return round(sum(counts) / spoken, 3)


def rate_sets(manifests: Path, data_dir: Path, name: str = "open_yap") -> dict[str, int]:
    transcripts: dict[str, dict[str, list[dict]]] = {}
    counts = {}
    for split in ("train", "val"):
        out = []
        for r in rows(manifests / name / f"{split}.jsonl"):
            if r["event"] != "pause":
                continue
            if r["session"] not in transcripts:
                session = json.loads((data_dir / name / "sessions" / f"{r['session']}.json").read_text())["transcripts"]
                transcripts[r["session"]] = {key.upper(): session[key]["words"] for key in ("a", "b")}
            rate = speaking_rate(transcripts[r["session"]][r["speaker"]], r["audio_start"], r["audio_end"])
            if rate is not None:
                out.append({**r, "speaking_rate": rate})
        write(manifests / f"{name}_rate" / f"{split}.jsonl", out)
        counts[f"{name}_rate/{split}"] = len(out)
    return counts


# --- sample --------------------------------------------------------------------------------------------------------

def in_sample(row_id: str, share: float) -> bool:
    return int(hashlib.sha1(f"sample:{row_id}".encode()).hexdigest()[:8], 16) % 10000 < share * 10000


def sample_set(manifests: Path, sets: tuple[str, ...], share: float, out: str) -> dict[str, int]:
    counts, kept = {}, []
    for name in sets:
        chosen = [r for r in rows(manifests / name / "train.jsonl") if in_sample(r["id"], share)]
        counts[name] = len(chosen)
        kept += chosen
    write(manifests / out / "train.jsonl", kept)
    return {**counts, f"{out}/train": len(kept)}


# --- echo ----------------------------------------------------------------------------------------------------------

ECHO_SETS = ("perit", "otospeech_task", "open_yap")
ECHO_FLOOR_SETS = ("floor_dense", "open_yap_floor")  # overlaps read at several reaction times
ECHO_QUIET_S, ECHO_QUIET_P = 1.5, 0.3   # "the caller made no sound": no frame of the last 1.5 s reaches this speech probability
ECHO_HEARD_S = 3.0                      # what the echo skill hears of each side
ECHO_CAPS = {"train": {"agent_alone": 12000, "double_talk": 9000, "caller_alone": 6000},
             "val": {"agent_alone": 1500, "double_talk": 1200, "caller_alone": 800}}


def partner(path: str) -> str:
    """The other side's own track of a two-person call."""
    a, b = (".ch0.", ".ch1.") if ".ch0." in path else (".ch1.", ".ch0.")
    return path.replace(a, b)


def fraction(row_id: str, salt: str) -> float:
    return int(hashlib.sha1(f"{salt}:{row_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def speech_in(vad, path: Path, start: float, end: float) -> float:
    """The highest speech probability in [start, end] of a track (the detector hears one second more first, to settle)."""
    from model.data import read_window
    from prepare_duplex import WINDOW
    lead = max(0.0, start - 1.0)
    p = vad.probabilities(read_window(path, lead, end))
    return float(p[int((start - lead) * RATE / WINDOW):].max(initial=0.0))


def echo_rows(base: list[dict], floors: list[dict], data_dir: Path, vad, caps: dict[str, int]) -> list[dict]:
    """The three kinds of moment from one set's rows, at most caps[kind] of each, chosen by id (the same every time)."""
    def keep(r: dict, kind: str, **fields) -> dict:
        return {"id": f"{r['id']}/echo/{kind}", "corpus": r["corpus"], "session": r["session"], "group": r.get("group"), "kind": kind,
                "audio_kind": "own_track", "sample_rate": RATE, **fields}

    pauses = sorted((r for r in base if r["event"] == "pause" and r.get("audio_kind") == "own_track" and ".ch" in r["audio_path"]),
                    key=lambda r: fraction(r["id"], "echo"))
    out, alone = [], 0
    for r in pauses:                       # the talker of this pause is the agent; the listener's track is the caller's
        if alone >= caps["agent_alone"]:
            break
        end = round(r["decision_time"] - 0.1 - 0.9 * fraction(r["id"], "back"), 3)   # the agent is in mid-speech
        mic = partner(r["audio_path"])
        if end < ECHO_HEARD_S or not (data_dir / mic).exists():
            continue
        if speech_in(vad, data_dir / mic, end - ECHO_QUIET_S, end) < ECHO_QUIET_P:
            out.append(keep(r, "agent_alone", audio_path=mic, agent_path=r["audio_path"], audio_start=round(max(0.0, end - CONTEXT_S), 3),
                            audio_end=end, agent_active=True))
            alone += 1
    overlaps = sorted((r for r in floors if r.get("overlap_class") in ("backchannel", "barge_in")), key=lambda r: fraction(r["id"], "echo"))
    for r in overlaps[: caps["double_talk"]]:   # the caller speaks over the other side, who holds the floor
        out.append(keep(r, "double_talk", audio_path=r["audio_path"], agent_path=partner(r["audio_path"]), audio_start=r["audio_start"],
                        audio_end=r["audio_end"], agent_active=True, overlap_class=r["overlap_class"], reaction_s=r.get("reaction_s")))
    for r in pauses[::-1][: caps["caller_alone"]]:   # the caller is the talker; the other side may or may not be talking
        agent = partner(r["audio_path"])
        if not (data_dir / agent).exists():
            continue
        active = speech_in(vad, data_dir / agent, max(0.0, r["audio_end"] - ECHO_HEARD_S), r["audio_end"]) >= 0.5
        out.append(keep(r, "caller_alone", audio_path=r["audio_path"], agent_path=agent, audio_start=r["audio_start"], audio_end=r["audio_end"],
                        agent_active=bool(active)))
    return out


def echo_sets(manifests: Path, data_dir: Path, sets: tuple[str, ...] = ECHO_SETS, vad=None) -> dict[str, int]:
    if vad is None:
        from prepare_duplex import Silero  # the detector that made the labels
        vad = Silero()
    counts = {}
    for split in ("train", "val"):
        floors = [r for name in ECHO_FLOOR_SETS if (manifests / name / f"{split}.jsonl").exists() for r in rows(manifests / name / f"{split}.jsonl")]
        out = []
        for name in sets:
            caps = {kind: cap // len(sets) for kind, cap in ECHO_CAPS[split].items()}
            out += echo_rows(rows(manifests / name / f"{split}.jsonl"), [r for r in floors if r["corpus"] == name], data_dir, vad, caps)
        write(manifests / "echo" / f"{split}.jsonl", out)
        for r in out:
            counts[f"{split}/{r['kind']}"] = counts.get(f"{split}/{r['kind']}", 0) + 1
    return counts


# --- silence -------------------------------------------------------------------------------------------------------

def later(record: dict, delay: float) -> dict | None:
    """A pause event read `delay` seconds into its silence; None when the speaker has resumed by then."""
    pause = record.get("pause_s")  # None: the speaker never spoke again
    if pause is not None and pause <= delay + STILL_SILENT_MARGIN_S:
        return None
    end = round(record["decision_time"] + delay, 3)
    resumes = record.get("will_continue")
    if resumes is not None:
        resumes = pause is not None and pause - delay <= WILL_CONTINUE_S
    return {**record, "id": f"{record['id']}+{delay:g}", "decision_time": end, "audio_end": end,
            "audio_start": round(max(0.0, end - CONTEXT_S), 3), "will_continue": resumes, "silence_s": delay}


def silence_sets(manifests: Path, sets: tuple[str, ...] = CALL_SETS, train_delays: tuple[float, ...] = TRAIN_SILENCE_S,
                 suffix: str = "silence", val_delays: tuple[float, ...] = (VAL_SILENCE_S,)) -> dict[str, int]:
    counts = {}
    for name in sets:
        for split, delays in (("train", train_delays), ("val", val_delays), ("test", val_delays)):
            source = manifests / name / f"{split}.jsonl"
            if split == "test" and not (source.exists() and source.stat().st_size):
                continue
            records = rows(source)
            out = [r for r in records if r["event"] != "pause"]
            out += [moved for r in records if r["event"] == "pause" for d in delays if (moved := later(r, d))]
            if split == "val" and len(out) > VAL_CAP:  # a fixed sample: validation runs at every epoch
                out = sorted(out, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())[:VAL_CAP]
            write(manifests / f"{name}_{suffix}" / f"{split}.jsonl", out)
            counts[f"{name}_{suffix}/{split}"] = len(out)
    return counts


# --- holdout -------------------------------------------------------------------------------------------------------
def speaker_groups(records: list[dict]) -> dict[str, str]:
    """session: the name of its group. Sessions that share a speaker are one group, so no voice is on both sides."""
    group: dict[str, str] = {}
    def find(key: str) -> str:
        while group.setdefault(key, key) != key:
            group[key] = key = group[group[key]]
        return key
    for record in records:
        a, b = find("session " + record["session"]), find("speaker " + str(record.get("speaker_global") or record["id"]))
        group[max(a, b)] = min(a, b)
    return {r["session"]: find("session " + r["session"]) for r in records}


def holdout_set(manifests: Path, name: str, out: str, share: float = 0.5) -> dict[str, int]:
    records = rows(manifests / name / "val.jsonl")
    groups = speaker_groups(records)
    test = {session for session, g in groups.items() if fraction(g, "holdout") < share}
    target = manifests / out
    write(target / "val.jsonl", [r for r in records if r["session"] not in test])
    write(target / "test.jsonl", [r for r in records if r["session"] in test])
    link = target / "train.jsonl"
    link.unlink(missing_ok=True)
    link.symlink_to(Path("..") / name / "train.jsonl")
    return {"val": len(records) - sum(r["session"] in test for r in records), "test": sum(r["session"] in test for r in records),
            "val_sessions": len(set(groups) - test), "test_sessions": len(test)}


# --- phone ---------------------------------------------------------------------------------------------------------

def lag(reference: np.ndarray, coded: np.ndarray, limit_s: float = 0.15) -> int:
    """How many samples `coded` runs behind `reference` (codecs delay their output), from the loudness contours."""
    hop = 16  # 1 ms
    n = min(len(reference), len(coded), RATE * 60) // hop * hop
    a = np.abs(reference[:n]).reshape(-1, hop).mean(1); b = np.abs(coded[:n]).reshape(-1, hop).mean(1)
    a, b = a - a.mean(), b - b.mean()
    shifts = range(-int(limit_s * 1000), int(limit_s * 1000) + 1)
    scores = [float(np.dot(a[max(0, -s): len(a) - max(0, s)], b[max(0, s): len(b) - max(0, -s)])) for s in shifts]
    return shifts[int(np.argmax(scores))] * hop


def through_codec(audio: np.ndarray, codec: str) -> np.ndarray:
    """16 kHz audio encoded at 8 kHz with `codec`, decoded, back at 16 kHz, time-aligned, the same length."""
    suffix, encoder, reader = CODECS[codec]
    with tempfile.TemporaryDirectory() as tmp:
        source, coded = Path(tmp) / "in.wav", Path(tmp) / f"coded{suffix}"
        sf.write(source, audio, RATE, subtype="PCM_16")
        quiet = ["ffmpeg", "-v", "error", "-y"]
        subprocess.run([*quiet, "-i", str(source), "-ar", "8000", "-ac", "1", *encoder, str(coded)], check=True)
        decoded = subprocess.run([*quiet, *reader, "-i", str(coded), "-ar", str(RATE), "-ac", "1", "-f", "f32le", "pipe:1"],
                                 check=True, capture_output=True).stdout
    out = np.frombuffer(decoded, np.float32)
    behind = lag(audio, out)
    out = out[behind:] if behind >= 0 else np.concatenate([np.zeros(-behind, np.float32), out])
    return np.pad(out, (0, max(0, len(audio) - len(out))))[: len(audio)].astype(np.float32)


def coded_path(path: str, codec: str) -> str:
    """perit/audio/x.ch0.flac -> perit/audio_g723/x.ch0.flac"""
    parts = Path(path).parts
    return str(Path(parts[0], f"{parts[1]}_{codec}", *parts[2:]))


def phone_sets(manifests: Path, data_dir: Path, sets: tuple[str, ...] = CALL_SETS, codecs: tuple[str, ...] = tuple(CODECS)) -> dict[str, int]:
    counts = {}
    for name in sets:
        records = rows(manifests / name / "val.jsonl")
        write(manifests / f"{name}_phone" / "val.jsonl", [{**r, "line": "landline"} for r in records])
        counts[f"{name}_phone"] = len(records)
        files = sorted({r[key] for r in records for key in PATH_KEYS if r.get(key)})
        for codec in codecs:
            for path in files:
                target = data_dir / coded_path(path, codec)
                if not target.exists():
                    audio, rate = sf.read(data_dir / path, dtype="float32")
                    if rate != RATE or audio.ndim != 1:
                        raise ValueError(f"{path}: expected 16 kHz mono audio")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(target, through_codec(audio, codec), RATE, subtype="PCM_16")
            write(manifests / f"{name}_{codec}" / "val.jsonl",
                  [{**r, **{key: coded_path(r[key], codec) for key in PATH_KEYS if r.get(key)}} for r in records])
            counts[f"{name}_{codec}"] = len(records)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("floor", "phone", "silence", "confirmed", "rate", "sample", "echo", "holdout"))
    parser.add_argument("--share", type=float, default=None, help="sample: share of training rows kept (0.3); holdout: share tested (0.5)")
    parser.add_argument("--sets", default=",".join(CALL_SETS), help="two-person sets to derive from")
    parser.add_argument("--out", default="floor_dense", help="floor: name of the set that is written")
    parser.add_argument("--delays", default=",".join(map(str, TRAIN_SILENCE_S)), help="silence: seconds into the pause, training split")
    parser.add_argument("--val-delays", default=str(VAL_SILENCE_S), help="silence: seconds into the pause, validation and test splits")
    parser.add_argument("--suffix", default="silence", help="silence: the sets are written as <set>_<suffix>")
    args = parser.parse_args()
    manifests, sets = DATA_DIR / "manifests", tuple(args.sets.split(","))
    seconds = lambda text: tuple(map(float, text.split(",")))
    print(json.dumps({"floor": lambda: floor_sets(manifests, sets, args.out), "phone": lambda: phone_sets(manifests, DATA_DIR, sets),
                      "confirmed": lambda: confirmed_sets(manifests, DATA_DIR), "rate": lambda: rate_sets(manifests, DATA_DIR),
                      "sample": lambda: sample_set(manifests, sets, args.share or 0.3, args.out),
                      "echo": lambda: echo_sets(manifests, DATA_DIR),
                      "holdout": lambda: holdout_set(manifests, sets[0], args.out, args.share or 0.5),
                      "silence": lambda: silence_sets(manifests, sets, seconds(args.delays), args.suffix,
                                                      seconds(args.val_delays))}[args.what]()))


if __name__ == "__main__":
    main()
