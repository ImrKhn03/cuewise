"""Isolated speaker-screened validation data. No updates to the training corpus or splits."""
from contextlib import closing
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

from prepare_duplex import (DATA_DIR, SOURCES, SILERO, Silero, Conversation, label_conversation,
                            same_person, otospeech_conversations, split_channels)
from .integrity import sha

WORK = Path("runs/full-v092")
FRESH = DATA_DIR / "full_v092_val"
REV = "2414bdaaa9c9ea8e189f5baae4b736a0fa3a759e"
SHARDS = (80, 95, 110, 125, 140)
LIMIT = 12
CORPUS = "otospeech_280h"
REPO = SOURCES[CORPUS]["repo"]


def speakers(meta):
    pair = sorted(meta["speakers"], key=lambda p: p["channel"])
    ids = tuple(p.get("speaker_id") for p in pair)
    if [p["channel"] for p in pair] != [0, 1] or not all(ids) or len(set(ids)) != 2:
        return ()
    return ids


def eligible(meta, excluded, profiles):
    ids = speakers(meta)
    return bool(ids) and not excluded.intersection(ids) and not any(
        same_person(p, q) for p in meta["speakers"] for q in profiles)


def main():
    from huggingface_hub import hf_hub_download
    frozen = WORK / "fresh.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    FRESH.mkdir(exist_ok=True)
    previous = otospeech_conversations(DATA_DIR / CORPUS)
    tasks = otospeech_conversations(DATA_DIR / "otospeech_task")
    if len(previous) < 298 or len(tasks) < 58:
        raise ValueError("missing prior recordings")
    profiles = [p for call in tasks for p in call.profiles]
    seen = {s for c in previous + tasks for s in c.speakers}
    sessions = {c.name for c in previous + tasks}
    chosen, archives = [], {}
    vad = Silero()
    for k in SHARDS:
        if len(chosen) >= LIMIT:
            break
        if shutil.disk_usage(FRESH).free < 3 * 1024**3:
            raise OSError("insufficient work space")
        name = f"data/train/shard-{k:06d}.tar"
        # Only the selected two-channel 16 kHz FLACs and derived labels are retained.
        with tempfile.TemporaryDirectory(dir=FRESH) as tmp:
            print("fetching", k, flush=True)
            path = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REV, local_dir=tmp))
            archives[k] = sha(path)
            with tarfile.open(path) as archive:
                members = {Path(m.name).name: m for m in archive if m.isfile()}
                for item in sorted(members):
                    if len(chosen) >= LIMIT:
                        break
                    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.json", item):
                        continue
                    stem = Path(item).stem
                    if stem in sessions or stem + ".flac" not in members:
                        continue
                    with closing(archive.extractfile(members[item])) as f:
                        meta = json.load(f)
                    if not eligible(meta, seen, profiles):
                        continue
                    ids = speakers(meta)
                    speech = Path(tmp) / (stem + ".flac")
                    with closing(archive.extractfile(members[speech.name])) as f, speech.open("xb") as dst:
                        shutil.copyfileobj(f, dst)
                    tracks = split_channels(speech, FRESH / "audio")
                    speech.unlink()
                    masked = tuple((float(r["start"]), float(r["end"])) for r in meta.get("redacted_segments") or []
                                   if r.get("start") is not None and r.get("end") is not None)
                    c = Conversation(stem, stem, tuple(str(p.relative_to(DATA_DIR)) for p in tracks), ids, masked)
                    rows, _, _ = label_conversation(c, CORPUS, vad)
                    if not rows:
                        continue
                    chosen.append([{**r, "split": "val"} for r in rows])
                    sessions.add(stem)
                    seen.update(ids)
                    print("labelled", k, len(chosen), len(rows), flush=True)
        print("shard completed", k, len(chosen), flush=True)
    if not chosen:
        raise ValueError("no new speakers")
    manifest = FRESH / "val.jsonl"
    with manifest.open("x") as f:
        for rows in chosen:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    report = dict(source=REPO, revision=REV, archive_sha256=archives, manifest=sha(manifest),
                  vad=sha(SILERO), code=sha(__file__), sessions=len(chosen), speakers=2*len(chosen),
                  previous_sessions=len(previous), task_sessions=len(tasks), plan=sha(WORK/"plan.json"))
    with frozen.open("x") as f:
        json.dump(report, f, indent=2)
    print("ready", len(chosen))


if __name__ == "__main__":
    main()
