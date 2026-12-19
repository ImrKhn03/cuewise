"""Independent fixed-timer comparison with the same resume and missed-turn rules."""
import json
from pathlib import Path
import numpy as np

from model.full_records import OUT, ROOT, HELD, sample, turn_rows
from model.fresh_calls import WORK
from model.record_reads import CHECK, select
from model.integrity import dataset_key
from model.repeated import Replay, describe


def replay(rows):
    if not rows or any(r["split"] != "val" or type(r["end_of_turn"]) is not bool for r in rows):
        raise ValueError("expected labelled validation pauses")
    return Replay(np.array([r["pause_s"] if r["pause_s"] is not None else np.inf for r in rows]),
                  np.array([r["end_of_turn"] for r in rows]), np.empty((len(rows), 0, 0)),
                  np.array([r["session"] for r in rows]))


def fixed(data, ms):
    return describe(data, np.full(len(data.end), ms))


def matched(data, target_mean):
    # Penalty for missing a true end makes mean delay different from the timer value.
    # Match using end pauses alone. Break ties by the shorter nominal wait.
    grid = np.arange(200, 1501)
    ends = np.sort(data.pause[data.end])
    if not len(ends) or not np.isfinite(target_mean):
        raise ValueError("missing turn ends or delay")
    missed = np.searchsorted(ends, grid / 1000, side="right")
    mean = grid + (1500 - grid) * (missed / len(ends))
    ms = int(grid[np.argmin(abs(mean - target_mean))])
    return dict(wait_ms=ms, **fixed(data, ms))


def summary(data, arms):
    return {**arms, **{f"fixed_{w}": fixed(data, w) for w in (500, 650, 800)},
            **{f"matched_{k}": matched(data, arms[k]["mean_ms"]) for k in ("full", "smart")}}


def main():
    prior = select(ROOT / "manifests" / CHECK / "val.jsonl", 50)
    first = turn_rows(HELD)
    pool = select(ROOT / "manifests" / HELD / "val.jsonl")
    second = [r for s in sorted({x["session"] for x in first})
              for r in sample([v for v in pool if v["session"] == s], 100)[50:]]
    shared = {k: len({r[k] for r in first} & {r[k] for r in second}) for k in ("session","speaker_global","id")}
    result = {"shared_between_26_session_passes": shared}
    docs = json.loads(Path("docs/full-v09.json").read_text())
    for key, rows in (("earlier_17", prior), ("turns", first), ("followup", second)):
        if key == "earlier_17":
            arms = docs["timing"]["development"][CHECK]
            expected = json.loads((OUT.parent / "repeated-v08" / f"{CHECK}.json").read_text())["audio_rows"]
        else:
            arms = docs[key]["repeated"]
            expected = docs[key]["data_key"]
        if dataset_key(rows, ROOT) != expected:
            raise ValueError("replay rows, labels or source audio changed")
        data = replay(rows)
        report = result[key] = summary(data, arms)
        print(key, report["fixed_800"], report["matched_full"], report["matched_smart"])
    with (WORK / "timers.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
