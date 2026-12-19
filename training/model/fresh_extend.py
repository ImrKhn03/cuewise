"""Extend the pre-score holdout by reading tar metadata before fetching eligible audio."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfFileSystem
from .fresh_calls import (DATA_DIR, FRESH, WORK, REPO, REV, CORPUS, LIMIT, Silero, sha, Conversation,
                          otospeech_conversations, speakers, eligible, label_conversation, split_channels)

ORDER = (*range(60, 80), *range(100, 110))


def remote(n):
    return f"datasets/{REPO}/data/train/shard-{n:06d}.tar"


def scan(n):
    fs = HfFileSystem()
    try:
        with fs.open(remote(n), revision=REV, block_size=32768) as f, tarfile.open(fileobj=f,mode="r:") as t:
            entries = {Path(m.name).name: m for m in t if m.isfile()}
            out = []
            for item, member in sorted(entries.items()):
                if not re.fullmatch(r"[a-zA-Z0-9_-]+\.json", item) or member.size > 100000:
                    continue
                audio = entries.get(Path(item).stem + ".flac")
                if audio is None:
                    continue
                with t.extractfile(member) as p:
                    out.append((Path(item).stem, json.load(p), audio.offset_data, audio.size))
            return out
    except Exception as e:
        print(n, type(e).__name__, flush=True)
        return None


def main():
    if (WORK / "extended.json").exists():
        raise FileExistsError("validation already extended")
    manifest = FRESH / "val.jsonl"
    info = json.loads((WORK / "fresh.json").read_text())
    if sha(manifest) != info["manifest"]:
        raise ValueError("changed manifest")
    base = [json.loads(line) for line in manifest.read_text().splitlines()]
    old = otospeech_conversations(DATA_DIR / CORPUS)
    task = otospeech_conversations(DATA_DIR / "otospeech_task")
    profiles = [p for c in task for p in c.profiles]
    seen = {s for c in old + task for s in c.speakers} | {r["speaker_global"] for r in base}
    sessions = {c.name for c in old + task} | {r["session"] for r in base}
    if len({r["speaker_global"] for r in base}) != info["speakers"]:
        raise ValueError("incomplete speaker metadata")
    picked, scanned = [], {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0, len(ORDER), 3):
            if len(picked) + info["sessions"] >= LIMIT:
                break
            batch = ORDER[i:i + 3]
            for k, entries in zip(batch, pool.map(scan, batch)):
                if entries is None:
                    raise ValueError(f"metadata unavailable for shard {k}")
                scanned[k] = len(entries)
                for stem, meta, offset, size in entries:
                    if len(picked) + info["sessions"] >= LIMIT:
                        break
                    if stem in sessions or not eligible(meta, seen, profiles):
                        continue
                    seen.update(speakers(meta))
                    sessions.add(stem)
                    picked.append((k, stem, meta, offset, size))
                print("screened", k, "eligible total", len(picked)+info["sessions"], flush=True)
    rows, vad, fs = base.copy(), Silero(), HfFileSystem()
    for k, stem, meta, offset, size in picked:
        if shutil.disk_usage(FRESH).free < 3 * 1024**3 or not 1000 < size < 200_000_000:
            raise ValueError("check remaining space and session size")
        with tempfile.TemporaryDirectory(dir=FRESH) as d:
            speech = Path(d) / (stem + ".flac")
            with fs.open(remote(k), revision=REV, block_size=1024*1024) as f:
                f.seek(offset)
                speech.write_bytes(f.read(size))
            if speech.stat().st_size != size:
                raise ValueError("incomplete audio")
            tracks = split_channels(speech, FRESH / "audio")
        masked = tuple((float(r["start"]), float(r["end"])) for r in meta.get("redacted_segments") or []
                       if r.get("start") is not None and r.get("end") is not None)
        c = Conversation(stem, stem, tuple(str(p.relative_to(DATA_DIR)) for p in tracks), speakers(meta), masked)
        batch, _, _ = label_conversation(c, CORPUS, vad)
        if {r["speaker_global"] for r in batch} != set(c.speakers):
            raise ValueError("incomplete speaker coverage")
        rows.extend({**r, "split": "val"} for r in batch)
        print("labelled total", len({r["session"] for r in rows}), flush=True)
    dest = FRESH / "extended.jsonl"
    with dest.open("x") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report = dict(scanned=scanned, manifest=sha(dest), sessions=len({r["session"] for r in rows}),
                  speakers=len({r["speaker_global"] for r in rows}), revision=REV,
                  prior_manifest=sha(manifest), plan=sha(WORK / "extension.json"), code=sha(__file__))
    with (WORK / "extended.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
