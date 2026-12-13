"""Build Cuewise manifests from two-party recordings with one speaker per channel (no transcripts needed).

    .venv-train/bin/python prepare_duplex.py perit                 # fetch, convert, label, write manifests
    .venv-train/bin/python prepare_duplex.py perit --skip-fetch    # relabel what is on disk

With each speaker on their own channel, who spoke when is measured, not guessed: Silero VAD runs on each track,
and its speech segments become talkspurts for the same labelling rules as the meeting corpora (`labels.py`):
pause -> end_of_turn / will_continue, overlap -> backchannel / barge_in / other. Training audio is each speaker's
OWN track, which is what a voice agent hears from its caller.

Two approximations, both because there is no transcript:
- A segment counts as a backchannel token when it lasts <= 1 s and at least half of it overlaps the other
  speaker's speech. Real backchannels ("mm-hm" over the other person) fit this; a short answer given after the
  other person stopped does not.
- Crosstalk: per recording, the level gap between the talker's microphone and the other microphone while only one
  person speaks is measured (Perit: about 73 dB). During overlap, activity on the quieter channel counts as leakage
  only when it is within LEAK_MARGIN_DB of that gap; quieter-but-real speech such as a soft backchannel is kept.

Sources:
    perit  - perit-ai/perit-duplex-support-en (CC BY 4.0, open): 45 role-played support calls, 5.1 h, 48 kHz.
             Split by performer pair: one pair is validation, the rest train. Test sets stay the frozen ones.
    otospeech_task - otoearth/otoSpeech-full-duplex-task-oriented-20h (CC BY 4.0, gated: needs `hf auth login`
             and accepted terms): 58 two-person task sessions, 20 h, stereo 48 kHz WebDataset shards. Speakers recur
             across sessions, so splits are speaker-disjoint groups; redacted segments are masked (terms of use).
    otospeech_280h - otoearth/otoSpeech-full-duplex-280h (CC BY 4.0, gated): open conversation in the same format,
             151 shards of about 1.9 h. `--max-shards N` takes the first N; each shard is deleted once converted.
    open_yap - TheAgenticDataCompany/open-yap-1k (CC BY 4.0), the open sample: 16 conversations between friends,
             8.9 h, one 48 kHz FLAC per speaker, word-timed transcripts (kept in sessions/ for later text labels).
             Four pairs of friends: the pair with the fewest hours is validation.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import re
import subprocess
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

import corpus as C
import labels as L
from corpus import DATA_DIR

RATE = 16_000
WINDOW = 512  # Silero v5 frame at 16 kHz (32 ms)
SPEECH_ON, SPEECH_OFF = 0.5, 0.35
MIN_SPEECH_S, MIN_SILENCE_S = 0.15, 0.10
BLEED_DB = 10.0  # floor for the leakage gap
LEAK_MARGIN_DB = 10.0
MIN_SOLO_FRAMES = 300  # ~10 s of one-person speech to measure leakage
BC_MAX_S, BC_OVERLAP_SHARE = 1.0, 0.5
SILERO = Path.home() / "Desktop/optraze/voiceFlow/voiceflow-server/models/silero_vad.onnx"
USER_AGENT = "cuewise-data"

SOURCES = {
    "perit": {"repo": "perit-ai/perit-duplex-support-en", "license": "CC BY 4.0"},
    "otospeech_task": {"repo": "otoearth/otoSpeech-full-duplex-task-oriented-20h", "license": "CC BY 4.0"},
    "otospeech_280h": {"repo": "otoearth/otoSpeech-full-duplex-280h", "license": "CC BY 4.0"},
    "open_yap": {"repo": "TheAgenticDataCompany/open-yap-1k", "license": "CC BY 4.0", "val_share": 0.1,
                 "shards": ("shard-00000.tar", "shard-00001.tar")},
}
# A larger set by the same collector can share speakers with a smaller one: its conversations with a speaker of the
# smaller set's validation split are left out, so that validation voices are never trained on. The two otoSpeech
# sets give speakers different ids, so a speaker is also recognised by what they wrote about themselves.
HOLD_OUT_VAL_SPEAKERS_OF = {"otospeech_280h": ("otospeech_task",)}
VAL_SHARE = 0.15  # of hours, for sources split by speaker groups


# --- fetching ---------------------------------------------------------------------------------------------------

def _get(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    return dest


def split_channels(wav: Path, out_dir: Path) -> tuple[Path, Path]:
    """Stereo file -> two 16 kHz mono FLAC tracks (channel 0, channel 1)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    a, b = out_dir / f"{wav.stem}.ch0.flac", out_dir / f"{wav.stem}.ch1.flac"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), "-filter_complex",
                    "[0:a]channelsplit=channel_layout=stereo[l][r]", "-map", "[l]", "-ar", str(RATE), str(a),
                    "-map", "[r]", "-ar", str(RATE), str(b)], check=True)
    return a, b


def fetch_perit(root: Path) -> None:
    repo = SOURCES["perit"]["repo"]
    base = f"https://huggingface.co/datasets/{repo}/resolve/main/"
    tree = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/api/datasets/{repo}/tree/main/data", headers={"User-Agent": USER_AGENT}), timeout=60))
    if not (root / "metadata.csv").exists():
        _get(base + "data/metadata.csv", root / "metadata.csv")
    for item in sorted(tree, key=lambda f: f["path"]):
        if not item["path"].endswith(".wav"):
            continue
        stem = Path(item["path"]).stem
        if (root / "audio" / f"{stem}.ch1.flac").exists():
            continue
        wav = _get(base + item["path"], root / "raw" / Path(item["path"]).name)
        try:
            split_channels(wav, root / "audio")
        finally:
            wav.unlink(missing_ok=True)
        print("converted", stem, flush=True)


def fetch_otospeech(root: Path, repo: str, max_shards: int | None = None) -> None:
    """Stream WebDataset shards one at a time: each session's stereo FLAC -> two 16 kHz tracks, JSON kept."""
    from huggingface_hub import HfApi, hf_hub_download
    shards = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith("data/") and f.endswith(".tar"))[:max_shards]
    (root / "sessions").mkdir(parents=True, exist_ok=True)
    for shard in shards:
        done = root / "shards_done" / Path(shard).name
        if done.exists():
            continue
        tar_path = Path(hf_hub_download(repo, shard, repo_type="dataset", local_dir=root / "raw"))
        try:
            with tarfile.open(tar_path) as tar:
                for member in tar.getmembers():
                    name = Path(member.name).name
                    if name.endswith(".json"):
                        (root / "sessions" / name).write_bytes(tar.extractfile(member).read())
                    elif name.endswith(".flac"):
                        tmp = root / "raw" / name
                        tmp.write_bytes(tar.extractfile(member).read())
                        try:
                            split_channels(tmp, root / "audio")
                        finally:
                            tmp.unlink(missing_ok=True)
        finally:
            tar_path.unlink(missing_ok=True)
        done.parent.mkdir(parents=True, exist_ok=True); done.touch()
        print("converted", shard, flush=True)


def convert_open_yap(shard: Path, root: Path) -> list[str]:
    """One Open Yap shard: each speaker's 48 kHz track -> a 16 kHz mono FLAC (a is channel 0), JSON kept."""
    (root / "sessions").mkdir(parents=True, exist_ok=True); (root / "audio").mkdir(parents=True, exist_ok=True)
    done = []
    with tarfile.open(shard) as tar:
        for member in tar.getmembers():
            match = re.fullmatch(r"(conv_[0-9a-z]+)\.(json|a\.flac|b\.flac)", Path(member.name).name)
            if not match:  # previews, and any name that is not a plain conversation file
                continue
            name, kind = match.groups()
            if kind == "json":
                (root / "sessions" / f"{name}.json").write_bytes(tar.extractfile(member).read()); done.append(name)
                continue
            track = root / "audio" / f"{name}.ch{'ab'.index(kind[0])}.flac"
            if track.exists():
                continue
            tmp = root / "audio" / f"{name}.{kind[0]}.48k.flac"
            tmp.write_bytes(tar.extractfile(member).read())
            try:
                subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(tmp), "-ac", "1", "-ar", str(RATE),
                                str(track)], check=True)
            finally:
                tmp.unlink(missing_ok=True)
    return done


def fetch_open_yap(root: Path) -> None:
    from huggingface_hub import hf_hub_download
    for shard in SOURCES["open_yap"]["shards"]:
        path = hf_hub_download(SOURCES["open_yap"]["repo"], shard, repo_type="dataset", local_dir=root / "raw")
        print("converted", shard, len(convert_open_yap(Path(path), root)), "conversations", flush=True)


# --- voice activity ---------------------------------------------------------------------------------------------

class Silero:
    def __init__(self, path: Path = SILERO):
        options = ort.SessionOptions(); options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def probabilities(self, audio: np.ndarray) -> np.ndarray:
        """Speech probability per 32 ms frame."""
        state = np.zeros((2, 1, 128), np.float32)
        sr = np.array(RATE, np.int64)
        context = np.zeros(64, np.float32)  # Silero v5 expects the last 64 samples of the previous frame
        out = []
        for i in range(0, len(audio) - WINDOW + 1, WINDOW):
            frame = audio[i:i + WINDOW].astype(np.float32)
            x = np.concatenate([context, frame])[None, :]
            p, state = self.session.run(None, {"input": x, "state": state, "sr": sr})
            context = frame[-64:]
            out.append(float(p.reshape(-1)[0]))
        return np.array(out, np.float32)


def frame_db(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // WINDOW
    frames = audio[: n * WINDOW].reshape(n, WINDOW)
    return 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)


def segments(active: np.ndarray) -> list[tuple[float, float]]:
    """Boolean frames -> speech segments in seconds, gaps < MIN_SILENCE_S merged, segments < MIN_SPEECH_S dropped."""
    step = WINDOW / RATE
    spans, start = [], None
    for i, on in enumerate(active):
        if on and start is None:
            start = i
        elif not on and start is not None:
            spans.append([start * step, i * step]); start = None
    if start is not None:
        spans.append([start * step, len(active) * step])
    merged: list[list[float]] = []
    for a, b in spans:
        if merged and a - merged[-1][1] < MIN_SILENCE_S:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in merged if b - a >= MIN_SPEECH_S]


def hysteresis(p: np.ndarray) -> np.ndarray:
    on, out = False, np.zeros(len(p), bool)
    for i, v in enumerate(p):
        on = v >= SPEECH_ON if not on else v >= SPEECH_OFF
        out[i] = on
    return out


def two_channel_activity(a: np.ndarray, b: np.ndarray, vad: Silero) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    pa, pb = hysteresis(vad.probabilities(a)), hysteresis(vad.probabilities(b))
    n = min(len(pa), len(pb))
    pa, pb = pa[:n], pb[:n]
    da, db = frame_db(a)[:n], frame_db(b)[:n]
    # How far below the talker the other microphone sits when only one person speaks: that is what leakage looks
    # like in this recording. Activity on the quiet channel counts as leakage only if it is near that level; a
    # soft backchannel 15-25 dB under the talker is real speech. Too few solo frames -> fixed BLEED_DB.
    leak_ab = _leak_gap(da, db, pa & ~pb)  # A alone: how much lower B's mic is
    leak_ba = _leak_gap(db, da, pb & ~pa)
    bleed_a = pa & pb & (db - da > leak_ba - LEAK_MARGIN_DB)  # A "speaks" at about B-leakage level
    bleed_b = pa & pb & (da - db > leak_ab - LEAK_MARGIN_DB)
    return segments(pa & ~bleed_a), segments(pb & ~bleed_b)


def _leak_gap(talker_db: np.ndarray, other_db: np.ndarray, solo: np.ndarray) -> float:
    if solo.sum() < MIN_SOLO_FRAMES:
        return BLEED_DB + LEAK_MARGIN_DB
    return max(BLEED_DB + LEAK_MARGIN_DB, float(np.median(talker_db[solo] - other_db[solo])))


def words_from(own: list[tuple[float, float]], other: list[tuple[float, float]]) -> list[L.Word]:
    """VAD segments as pseudo-words: "mm" (backchannel-like) or "speech". See the module docstring."""
    out = []
    for a, b in own:
        overlap = sum(max(0.0, min(b, y) - max(a, x)) for x, y in other)
        short_over_other = (b - a) <= BC_MAX_S and overlap >= BC_OVERLAP_SHARE * (b - a)
        out.append(L.Word(a, b, "mm" if short_over_other else "speech"))
    return out


# --- manifests ----------------------------------------------------------------------------------------------------

@dataclass
class Conversation:
    name: str
    group: str  # speakers who must not cross splits (performer pair)
    tracks: tuple[str, str]  # relative paths of the two 16 kHz mono tracks
    speakers: tuple[str, str] = ("A", "B")  # stable speaker ids where the source has them
    redacted: tuple[tuple[float, float], ...] = ()  # removed audio: labels touching it are masked
    hours: float = 0.0
    profiles: tuple[dict, dict] = ({}, {})  # what each speaker wrote about themselves (otoSpeech)


def perit_conversations(root: Path) -> list[Conversation]:
    rows = {Path(r["file_name"]).stem: r for r in csv.DictReader(open(root / "metadata.csv"))}
    out = []
    for stem, r in sorted(rows.items()):
        a, b = root / "audio" / f"{stem}.ch0.flac", root / "audio" / f"{stem}.ch1.flac"
        if a.exists() and b.exists():
            out.append(Conversation(stem, r["speaker_pair"], (str(a.relative_to(DATA_DIR)), str(b.relative_to(DATA_DIR)))))
    return out


def otospeech_conversations(root: Path) -> list[Conversation]:
    out = []
    for meta in sorted((root / "sessions").glob("*.json")):
        d = json.loads(meta.read_text())
        a, b = root / "audio" / f"{meta.stem}.ch0.flac", root / "audio" / f"{meta.stem}.ch1.flac"
        if not (a.exists() and b.exists()):
            continue
        by_channel = {s["channel"]: s["speaker_id"] for s in d["speakers"]}
        redacted = tuple((float(r["start"]), float(r["end"])) for r in d.get("redacted_segments") or []
                         if r.get("start") is not None and r.get("end") is not None)
        profiles = {s["channel"]: s for s in d["speakers"]}
        out.append(Conversation(meta.stem, "", (str(a.relative_to(DATA_DIR)), str(b.relative_to(DATA_DIR))),
                                (by_channel.get(0, "A"), by_channel.get(1, "B")), redacted, float(d.get("duration", 0)) / 3600,
                                (profiles.get(0, {}), profiles.get(1, {}))))
    return out


def open_yap_conversations(root: Path) -> list[Conversation]:
    out = []
    for meta in sorted((root / "sessions").glob("*.json")):
        d = json.loads(meta.read_text())
        a, b = root / "audio" / f"{meta.stem}.ch0.flac", root / "audio" / f"{meta.stem}.ch1.flac"
        if a.exists() and b.exists():
            out.append(Conversation(meta.stem, "", (str(a.relative_to(DATA_DIR)), str(b.relative_to(DATA_DIR))),
                                    (d["speakers"]["a"]["speaker_id"], d["speakers"]["b"]["speaker_id"]),
                                    hours=float(d["duration_seconds"]) / 3600))
    return out


def same_person(a: dict, b: dict) -> bool:
    """Could two self-written profiles be one person? Same gender and the same job or the same personality type,
    where both wrote one. Deliberately loose: it is used to keep validation voices out of training."""
    text = lambda profile, key: str(profile.get(key) or "").strip().lower()
    return text(a, "gender") == text(b, "gender") and any(text(a, key) and text(a, key) == text(b, key) for key in ("job", "mbti"))


def without_people(conversations: list[Conversation], held_out: list[dict]) -> list[Conversation]:
    return [c for c in conversations if not any(same_person(p, h) for p in c.profiles for h in held_out)]


def speaker_groups(conversations: list[Conversation]) -> dict[str, str]:
    """Connected components of speakers who share a session: a component never crosses splits."""
    parent: dict[str, str] = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for c in conversations:
        parent[find(c.speakers[0])] = find(c.speakers[1])
    return {c.name: find(c.speakers[0]) for c in conversations}


def val_speakers(manifest: Path) -> set[str]:
    """The speakers of a set's validation split."""
    with open(manifest) as handle:
        return {json.loads(line)["speaker_global"] for line in handle if line.strip()}


def without_speakers(conversations: list[Conversation], held_out: set[str]) -> list[Conversation]:
    return [c for c in conversations if not set(c.speakers) & held_out]


def choose_val_groups(conversations: list[Conversation], share: float = VAL_SHARE) -> set[str]:
    """Smallest speaker groups first until about `share` of the hours; never the largest group."""
    hours: dict[str, float] = {}
    for c in conversations:
        hours[c.group] = hours.get(c.group, 0.0) + c.hours
    total, chosen, acc = sum(hours.values()), set(), 0.0
    for group, h in sorted(hours.items(), key=lambda kv: kv[1])[:-1]:
        if acc >= share * total:
            break
        chosen.add(group); acc += h
    return chosen


def label_conversation(conv: Conversation, corpus: str, vad: Silero) -> tuple[list[dict], dict[str, int], dict]:
    a, _ = sf.read(DATA_DIR / conv.tracks[0], dtype="float32")
    b, _ = sf.read(DATA_DIR / conv.tracks[1], dtype="float32")
    sa, sb = two_channel_activity(a, b, vad)
    redacted = list(conv.redacted)
    ids = conv.speakers if conv.speakers != ("A", "B") else (f"{conv.group}/{conv.name}/A", f"{conv.group}/{conv.name}/B")
    tracks = {"A": C.SpeakerTrack("A", ids[0], words_from(sa, sb), uncertain=redacted),
              "B": C.SpeakerTrack("B", ids[1], words_from(sb, sa), uncertain=redacted)}
    session = C.Session(corpus=corpus, session=conv.name, tracks=tracks, audio_path=conv.tracks[0],
                        audio_kind="own_track", ihm_paths={"A": conv.tracks[0], "B": conv.tracks[1]})
    records, dropped = C.build_examples(session)
    for r in records:  # every example uses the speaker's own track
        r["audio_path"] = r["ihm_path"] = r["ihm_source"]
        r["group"] = conv.group
    speech = {"A_speech_s": round(sum(y - x for x, y in sa), 1), "B_speech_s": round(sum(y - x for x, y in sb), 1),
              "duration_s": round(len(a) / RATE, 1)}
    return records, dropped, speech


_VAD: Silero | None = None


def _label(job: tuple[Conversation, str]) -> tuple[list[dict], dict[str, int], dict]:
    """label_conversation for a worker process, which loads the voice activity model once."""
    global _VAD
    _VAD = _VAD or Silero()
    return label_conversation(job[0], job[1], _VAD)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--val-group", default=None, help="group held out for validation (default: the last one)")
    ap.add_argument("--max-shards", type=int, default=None, help="otoSpeech: fetch only the first N shards")
    ap.add_argument("--jobs", type=int, default=1, help="conversations labelled at the same time")
    args = ap.parse_args()
    root = DATA_DIR / args.source
    if args.source == "perit":
        if not args.skip_fetch:
            fetch_perit(root)
        conversations = perit_conversations(root)
        val_groups = {args.val_group or sorted({c.group for c in conversations})[-1]}
    else:
        if not args.skip_fetch:
            fetch_open_yap(root) if args.source == "open_yap" else fetch_otospeech(root, SOURCES[args.source]["repo"], args.max_shards)
        conversations = open_yap_conversations(root) if args.source == "open_yap" else otospeech_conversations(root)
        for other in HOLD_OUT_VAL_SPEAKERS_OF.get(args.source, ()):
            ids = val_speakers(DATA_DIR / "manifests" / other / "val.jsonl")
            people = [p for c in otospeech_conversations(DATA_DIR / other) for i, p in zip(c.speakers, c.profiles) if i in ids]
            kept = without_people(without_speakers(conversations, ids), people)
            print(f"left out {len(conversations) - len(kept)} of {len(conversations)} conversations with a validation speaker of {other}", flush=True)
            conversations = kept
        groups = speaker_groups(conversations)
        for c in conversations:
            c.group = groups[c.name]
        val_groups = choose_val_groups(conversations, SOURCES[args.source].get("val_share", VAL_SHARE))
    out = DATA_DIR / "manifests" / args.source
    out.mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"{s}.jsonl", "w") for s in ("train", "val", "test")}
    stats: dict = {"val_groups": sorted(val_groups), "license": SOURCES[args.source]["license"], "conversations": {}, "dropped": {},
                   "counts": {}}
    jobs = [(conv, args.source) for conv in conversations]
    pool = multiprocessing.get_context("spawn").Pool(args.jobs) if args.jobs > 1 else None
    try:
        for conv, (records, dropped, speech) in zip(conversations, pool.imap(_label, jobs) if pool else map(_label, jobs)):
            split = "val" if conv.group in val_groups else "train"
            for r in records:
                r["split"] = split
                files[split].write(json.dumps(r) + "\n")
                key = f"{split}/{r['event']}" + (f"/{r['overlap_class']}" if r["event"] == "overlap" else
                                                 f"/eot={r['end_of_turn']}")
                stats["counts"][key] = stats["counts"].get(key, 0) + 1
            for k, v in dropped.items():
                stats["dropped"][k] = stats["dropped"].get(k, 0) + v
            stats["conversations"][conv.name] = {"split": split, **speech, "examples": len(records)}
            print(conv.name, split, len(records), speech, flush=True)
    finally:
        for f in files.values():
            f.close()
        if pool:
            pool.terminate()
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats["counts"], indent=2))


if __name__ == "__main__":
    main()
