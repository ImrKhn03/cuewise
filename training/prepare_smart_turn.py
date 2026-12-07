"""Import the English part of Pipecat's Smart Turn data (CC BY 4.0) as Cuewise manifests.

Sources (Hugging Face, licence tag ``cc-by-4.0``, checked 2026-12-06):
    pipecat-ai/smart-turn-data-v3.2-train   83 parquet shards, 41.4 GB, 270,946 clips, 23 languages
    pipecat-ai/smart-turn-data-v3.2-test    10 parquet shards,  4.8 GB,  31,527 clips

Shards mix languages, so the whole shard must be fetched to keep its English rows.
Each shard (~500 MB) is downloaded, filtered to ``language == "eng"``, written as a
smaller parquet under ``data/smart_turn/``, and deleted, so peak extra disk use is one
shard. A full train+test pass downloads ~46 GB (about a quarter is English): it refuses
to start above ``--max-download-gb`` (default 20).

Labels: ``endpoint_bool`` -> ``end_of_turn``. Smart Turn clips end at the decision point
already; ``will_continue`` and overlap classes are unknown (null). Speakers are not
identified, so val is a 5% hash of clip ids (speaker leakage between train and val is
possible) and test is Pipecat's own test set.

Usage:
    .venv/bin/python prepare_smart_turn.py --max-shards 1          # one train shard (validation)
    .venv/bin/python prepare_smart_turn.py --max-download-gb 50    # everything (~46 GB)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

from audio_fetch import USER_AGENT, download, free_bytes
from corpus import DATA_DIR

REPO = "pipecat-ai/smart-turn-data-v3.2-{split}"
OUT = DATA_DIR / "smart_turn"
LANG = "eng"
ROW_GROUP = 8


def list_shards(split: str) -> list[tuple[str, int]]:
    url = f"https://huggingface.co/api/datasets/{REPO.format(split=split)}/tree/main/data"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        files = json.load(resp)
    return sorted((f["path"], f["size"]) for f in files if f["path"].endswith(".parquet"))


def val_bucket(clip_id: str) -> bool:
    return int(hashlib.sha1(clip_id.encode()).hexdigest()[:8], 16) % 100 < 5


def import_shard(split: str, path: str, raw_dir: Path) -> Path:
    """Fetch one shard, keep its English rows in ``data/smart_turn/<split>/``, delete it."""
    out = OUT / split / Path(path).name
    url = f"https://huggingface.co/datasets/{REPO.format(split=split)}/resolve/main/{path}"
    shard = download(url, raw_dir / Path(path).name, fmt="raw")
    try:
        table = pq.read_table(shard)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Small row groups: training reads single clips in shuffled order (model/data.py read_parquet_clip).
        pq.write_table(table.filter(pc.equal(table["language"], LANG)), out, row_group_size=ROW_GROUP)
    finally:
        shard.unlink(missing_ok=True)
    return out


def manifest_rows(split: str, shard: Path) -> list[dict]:
    cols = ["id", "endpoint_bool", "midfiller", "endfiller", "synthetic", "dataset"]
    rows = []
    for i, r in enumerate(pq.read_table(shard, columns=cols).to_pylist()):
        rows.append({
            "id": f"smart_turn/{r['id']}",
            "corpus": "smart_turn",
            "session": r["dataset"],
            "speaker": None,
            "event": "pause",
            "split": "test" if split == "test" else ("val" if val_bucket(r["id"]) else "train"),
            "audio_path": str(shard.relative_to(DATA_DIR)),
            "audio_row": i,
            "end_of_turn": bool(r["endpoint_bool"]),
            "will_continue": None,
            "overlap_class": None,
            "midfiller": r["midfiller"],
            "endfiller": r["endfiller"],
            "synthetic": r["synthetic"],
        })
    return rows


def write_manifests() -> dict:
    """Rebuild the manifests from every imported shard (idempotent)."""
    man = DATA_DIR / "manifests" / "smart_turn"
    man.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    files = {sp: open(man / f"{sp}.jsonl", "w") for sp in ("train", "val", "test")}
    try:
        for split in ("train", "test"):
            for shard in sorted((OUT / split).glob("*.parquet")):
                for r in manifest_rows(split, shard):
                    files[r["split"]].write(json.dumps(r) + "\n")
                    c = counts.setdefault(r["split"], {"clips": 0, "end_of_turn": 0, "synthetic": 0})
                    c["clips"] += 1
                    c["end_of_turn"] += r["end_of_turn"]
                    c["synthetic"] += bool(r["synthetic"])
    finally:
        for f in files.values():
            f.close()
    (man / "stats.json").write_text(json.dumps(counts, indent=2))
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-shards", type=int, default=None, help="per split; omit for all")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--max-download-gb", type=float, default=20.0)
    args = ap.parse_args()
    plan = {sp: [(p, sz) for p, sz in list_shards(sp)[: args.max_shards]
                 if not (OUT / sp / Path(p).name).exists()] for sp in args.splits}
    total = sum(sz for shards in plan.values() for _, sz in shards)
    print(f"{sum(map(len, plan.values()))} shards, {total / 1e9:.1f} GB to stream; {free_bytes(OUT) / 1e9:.1f} GB free")
    if total / 1e9 > args.max_download_gb:
        raise SystemExit(f"refusing: {total / 1e9:.1f} GB exceeds --max-download-gb {args.max_download_gb}")
    for split, shards in plan.items():
        for path, _ in shards:
            print(f"{split}/{path} -> {import_shard(split, path, DATA_DIR / 'smart_turn_raw').relative_to(DATA_DIR)}")
    print(json.dumps(write_manifests(), indent=2))


if __name__ == "__main__":
    main()
