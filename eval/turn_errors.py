"""Group development pauses by what both sides of the call did around them, and check whether the turn labels cap accuracy.

    PYTHONPATH=training:python:eval .venv-train/bin/python eval/turn_errors.py runs/delay-plan/reads

A turn label records who spoke next, not whether the caller had finished. Four timing patterns make that record
ambiguous: talk over the caller's last half second, a partner whose "turn" is a short acknowledgment the caller
talks straight after, a partner who never answers so the caller goes on, and a partner who murmurs during the pause
without taking it. Speech is found by frame energy on each side's own track.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from model.parent_reads import PARENT, saved
from model.record_reads import FIT, select
from prepare_derived import partner

ROOT = Path("training/data")
FRAME_S = 0.02
GROUPS = ("crosstalk", "acknowledgment_taken_as_floor", "nobody_answered", "partner_murmur", "clean")


@lru_cache(maxsize=64)
def activity(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    frame = round(rate * FRAME_S)
    n = len(audio) // frame
    level = 10 * np.log10((audio[:n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-10)
    return level > np.percentile(level, 10) + 12


def frames(t: float) -> int:
    return max(0, round(t / FRAME_S))


def speaks(active: np.ndarray, start: float, stop: float) -> bool:
    return bool(active[frames(start):frames(stop)].any())


def run_s(active: np.ndarray, start: float, gap_s: float = 0.3) -> float:
    i, quiet, end = frames(start), 0, frames(start)
    while i < len(active) and quiet * FRAME_S < gap_s:
        quiet = 0 if active[i] else quiet + 1
        end = i + 1 if active[i] else end
        i += 1
    return (end - frames(start)) * FRAME_S


def next_onset_s(active: np.ndarray, start: float, limit_s: float = 10.0) -> float:
    hits = np.flatnonzero(active[frames(start):frames(start + limit_s)])
    return hits[0] * FRAME_S if len(hits) else np.inf


def group(row) -> str:
    own_path = ROOT / next(row[k] for k in ("ihm_path", "ihm_source", "audio_path") if row.get(k))
    own, other = activity(own_path), activity(ROOT / partner(str(own_path.relative_to(ROOT))))
    stop = row["decision_time"]
    if speaks(other, stop - 0.5, stop):
        return "crosstalk"
    if row["end_of_turn"]:
        onset = stop + (row.get("floor_after_s") or 0.0)
        reply = run_s(other, onset)
        back = next_onset_s(own, onset)
        return "acknowledgment_taken_as_floor" if reply < 1.0 and back < reply + 1.0 else "clean"
    pause = row["pause_s"] if row.get("pause_s") is not None else 1.5
    if speaks(other, stop + 0.1, stop + pause):
        return "partner_murmur"
    return "nobody_answered" if pause >= 1.0 else "clean"


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    if label.all() or not label.any():
        return float("nan")
    rank = score.argsort().argsort() + 1.0
    positives = label.sum()
    return float((rank[label].sum() - positives * (positives + 1) / 2) / (positives * (~label).sum()))


def confidently_wrong(score: np.ndarray, smart: np.ndarray, label: np.ndarray) -> np.ndarray:
    wrong = np.where(label, (score < .5) & (smart < .5), (score > .5) & (smart > .5))
    strength = np.abs(np.log(score / (1 - score))) + np.abs(np.log(smart / (1 - smart)))
    chosen = np.zeros(len(label), bool)
    for side in (True, False):
        pool = np.flatnonzero(wrong & (label == side))
        chosen[pool[np.argsort(-strength[pool])][:50]] = True
    return chosen


def summary(out: Path) -> dict:
    result = {}
    for name in FIT:
        rows = select(ROOT / "manifests" / name / "val.jsonl")
        values = saved(out, name, rows, ROOT, PARENT)
        score = np.clip(values[:, 0, 0], 1e-6, 1 - 1e-6)
        smart = np.clip(values[:, 0, -1], 1e-6, 1 - 1e-6)
        label = np.array([r["end_of_turn"] for r in rows])
        groups = np.array([group(r) for r in rows])
        wrong = confidently_wrong(score, smart, label)
        clean = groups == "clean"
        count = lambda mask: {g: int((mask & (groups == g)).sum()) for g in GROUPS}
        result[name] = {
            "finished": count(label), "unfinished": count(~label),
            "both_wrong_missed_finish": count(wrong & label), "both_wrong_false_finish": count(wrong & ~label),
            "auroc_first_read": {"all": auroc(score, label), "clean": auroc(score[clean], label[clean]),
                                 "smart_all": auroc(smart, label), "smart_clean": auroc(smart[clean], label[clean])},
            "clean_pauses": int(clean.sum()), "pauses": len(rows)}
    return result


def main():
    out = Path(sys.argv[1])
    result = summary(out)
    (out / "turn-errors.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
