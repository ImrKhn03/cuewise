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

Another language is kept apart: ``--language hin`` writes ``data/smart_turn_hin/`` and the manifests
``smart_turn_hin``. The shards must be fetched again for it, because only one language's rows are kept.

Usage:
    .venv/bin/python prepare_smart_turn.py --max-shards 1          # one train shard (validation)
    .venv/bin/python prepare_smart_turn.py --max-download-gb 50    # everything (~46 GB)
    .venv/bin/python prepare_smart_turn.py --language hin --splits train --max-download-gb 45
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import audio_fetch
from audio_fetch import USER_AGENT, download, free_bytes
from corpus import DATA_DIR

REPO = "pipecat-ai/smart-turn-data-v3.2-{split}"
OUT = DATA_DIR / "smart_turn"
LANG = "eng"
OTHERS = "others"  # smart_turn_others: a sample of the clips in every language that is not kept whole
ROW_GROUP = 8


def list_shards(split: str) -> list[tuple[str, int]]:
    url = f"https://huggingface.co/api/datasets/{REPO.format(split=split)}/tree/main/data"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        files = json.load(resp)
    return sorted((f["path"], f["size"]) for f in files if f["path"].endswith(".parquet"))


def val_bucket(clip_id: str) -> bool:
    return int(hashlib.sha1(clip_id.encode()).hexdigest()[:8], 16) % 100 < 5


def sampled(clip_id: str, share: float) -> bool:
    """A fixed `share` of the clips, chosen by id (independent of the validation choice)."""
    return int(hashlib.sha1(f"sample:{clip_id}".encode()).hexdigest()[:8], 16) % 10000 < share * 10000


def name_of(language: str) -> str:
    """English keeps the original names; another language gets its own folder and manifests."""
    return "smart_turn" if language == LANG else f"smart_turn_{language}"


def import_shard(split: str, path: str, raw_dir: Path, language: str = LANG, others_share: float = 0.0) -> Path:
    """Fetch one shard, keep one language's rows in ``data/<name>/<split>/``, delete it. With ``others_share``,
    that share of the clips in the remaining languages (not English, not ``language``) goes to
    ``data/smart_turn_others/<split>/``: a model trained on one language can lose the others unnoticed."""
    out = DATA_DIR / name_of(language) / split / Path(path).name
    rest = DATA_DIR / name_of(OTHERS) / split / Path(path).name
    url = f"https://huggingface.co/datasets/{REPO.format(split=split)}/resolve/main/{path}"
    shard = download(url, raw_dir / Path(path).name, fmt="raw")
    try:
        source = pq.ParquetFile(shard, buffer_size=4 << 20)  # streamed: a shard's audio column is one 500 MB chunk
        out.parent.mkdir(parents=True, exist_ok=True)
        part, rest_part = out.with_suffix(".part"), rest.with_suffix(".part")
        rest_writer = None
        if others_share:
            rest.parent.mkdir(parents=True, exist_ok=True)
            rest_writer = pq.ParquetWriter(rest_part, source.schema_arrow)
        # Read a few clips at a time (a whole shard is 500 MB of audio in memory). Small row groups: training reads
        # single clips in shuffled order (model/data.py read_parquet_clip).
        with pq.ParquetWriter(part, source.schema_arrow) as writer:
            for batch in source.iter_batches(batch_size=64):
                table = pa.Table.from_batches([batch])
                kept = table.filter(pc.equal(table["language"], language))
                if kept.num_rows:
                    writer.write_table(kept, row_group_size=ROW_GROUP)
                if rest_writer:
                    pick = [lang not in (LANG, language) and sampled(clip, others_share)
                            for lang, clip in zip(table["language"].to_pylist(), table["id"].to_pylist())]
                    if any(pick):
                        rest_writer.write_table(table.filter(pa.array(pick)), row_group_size=ROW_GROUP)
        if rest_writer:
            rest_writer.close()
            rest_part.rename(rest)
        part.rename(out)  # a shard counts as imported only once it is complete
    finally:
        shard.unlink(missing_ok=True)
    return out


def manifest_rows(split: str, shard: Path, corpus: str = "smart_turn") -> list[dict]:
    cols = ["id", "endpoint_bool", "midfiller", "endfiller", "synthetic", "dataset", "language"]
    rows = []
    for i, r in enumerate(pq.read_table(shard, columns=cols).to_pylist()):
        rows.append({
            "id": f"{corpus}/{r['id']}",
            "corpus": corpus,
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
            "language": r["language"],
        })
    return rows


def write_manifests(language: str = LANG) -> dict:
    """Rebuild a language's manifests from every imported shard (idempotent)."""
    name = name_of(language)
    man = DATA_DIR / "manifests" / name
    man.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    files = {sp: open(man / f"{sp}.jsonl", "w") for sp in ("train", "val", "test")}
    try:
        for split in ("train", "test"):
            for shard in sorted((DATA_DIR / name / split).glob("*.parquet")):
                for r in manifest_rows(split, shard, name):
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
    ap.add_argument("--language", default=LANG, help="the dataset's language code of the rows to keep (default: eng)")
    ap.add_argument("--others-share", type=float, default=0.0,
                    help="also keep this share of the clips in the remaining languages, in smart_turn_others")
    ap.add_argument("--reserve-gb", type=float, default=audio_fetch.DISK_RESERVE_BYTES / 1024**3,
                    help="stop before a download would leave less free disk than this")
    args = ap.parse_args()
    audio_fetch.DISK_RESERVE_BYTES = int(args.reserve_gb * 1024**3)
    out = DATA_DIR / name_of(args.language)
    plan = {sp: [(p, sz) for p, sz in list_shards(sp)[: args.max_shards]
                 if not (out / sp / Path(p).name).exists()] for sp in args.splits}
    total = sum(sz for shards in plan.values() for _, sz in shards)
    print(f"{sum(map(len, plan.values()))} shards, {total / 1e9:.1f} GB to stream; {free_bytes(OUT) / 1e9:.1f} GB free")
    if total / 1e9 > args.max_download_gb:
        raise SystemExit(f"refusing: {total / 1e9:.1f} GB exceeds --max-download-gb {args.max_download_gb}")
    for split, shards in plan.items():
        for path, _ in shards:
            kept = import_shard(split, path, DATA_DIR / "smart_turn_raw", args.language, args.others_share)
            print(f"{split}/{path} -> {kept.relative_to(DATA_DIR)} ({pq.read_metadata(kept).num_rows} clips)", flush=True)
    print(json.dumps(write_manifests(args.language), indent=2))
    if args.others_share:
        print(json.dumps(write_manifests(OTHERS), indent=2))


if __name__ == "__main__":
    main()
