"""Turn LiveKit's eot-bench-data (CC BY 4.0, https://huggingface.co/datasets/livekit/eot-bench-data) into Cuewise
test manifests. Evaluation only: the set has no training split, and it is one of the frozen test sets.

Every silence span in a user turn is one decision: ``eot`` (the turn is over) or ``hold`` (a mid-turn pause).
The model hears the turn from its start up to ``SCORE_AT_S`` into the silence, the benchmark's own 0.2 s score
point. Hold spans longer than 5 s are skipped, as the benchmark harness does. Clusters for confidence intervals
are conversations (the id before ``__user_turn``).

Usage: .venv/bin/python prepare_eot_bench.py en hi   (parquet files under data/eot_bench/<lang>/)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from corpus import DATA_DIR

SCORE_AT_S = 0.2
MAX_HOLD_S = 5.0


def rows(language: str) -> list[dict]:
    out = []
    for shard in sorted((DATA_DIR / "eot_bench" / language).glob("*.parquet")):
        table = pq.read_table(shard, columns=["id", "duration", "silence_spans", "cohort"])
        for i, r in enumerate(table.to_pylist()):
            conversation = r["id"].split("__user_turn")[0]
            for k, span in enumerate(r["silence_spans"] or []):
                if span["label"] == "hold" and span["end"] - span["start"] > MAX_HOLD_S:
                    continue
                out.append({"id": f"eot_bench/{r['id']}/{k}", "corpus": "eot_bench", "session": conversation,
                            "speaker": None, "event": "pause", "split": "test", "cohort": r["cohort"],
                            "audio_path": str(shard.relative_to(DATA_DIR)), "audio_row": i,
                            "clip_end": round(min(span["start"] + SCORE_AT_S, r["duration"]), 3),
                            "pause_s": round(span["end"] - span["start"], 3),
                            "end_of_turn": span["label"] == "eot", "will_continue": None, "overlap_class": None})
    return out


def main() -> None:
    for language in sys.argv[1:] or ["en"]:
        records = rows(language)
        out = DATA_DIR / "manifests" / f"eot_bench_{language}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        stats = {"decisions": len(records), "eot": sum(r["end_of_turn"] for r in records),
                 "conversations": len({r["session"] for r in records}),
                 "by_cohort": dict(Counter(f"{r['cohort']}/{'eot' if r['end_of_turn'] else 'hold'}" for r in records))}
        (out / "stats.json").write_text(json.dumps(stats, indent=2))
        print(language, json.dumps(stats))


if __name__ == "__main__":
    main()
