"""Choose Cuewise's live reply rule so it cuts in no more often than Smart Turn does in the engine. No training.

The engine asks Smart Turn once, 0.2 s into a pause: it replies then if P(end of turn) > 0.5, otherwise at the
1.5 s ceiling. It asks Cuewise at 0.2 s and again at 0.5, 0.8 and 1.2 s; Cuewise answers "reply after N ms of
silence" from its reply rule (log-odds of the latest read + slope x seconds >= level), kept between 0.2 and 1.5 s.
Both are replayed on the validation calls from the model reads `model.replay` stored. For Cuewise every (level,
slope) pair is tried. The pair reported for each call set is chosen on the OTHER sets: the fastest mean reply whose
false cut-off rate is no higher than Smart Turn's on each of them. The pair for the live test is chosen on all sets.

Reads are raw sigmoid scores; the exported model divides its logits by `--temperature`, so a raw (level, slope) is
the policy's end_of_turn_threshold = sigmoid(level / T) and silence_slope = slope / T.

    PYTHONPATH=training .venv-train/bin/python -m model.live_rule --replay runs/replay-v7 --model new --temperature 1.7411
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .data import clean
from .replay import evidence, fixed_wait, outcome, rule_replies

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_derived import later  # noqa: E402

ENGINE_READS = (0.2, 0.5, 0.8, 1.2)
CEILING_S = 1.5
LEVELS = np.round(np.arange(-3.0, 8.01, 0.1), 2)
SLOPES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0)


def smart_turn_engine(pause_s: np.ndarray, first_read: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """When the engine replies with Smart Turn: at 0.2 s if the one read says the turn is over, else at the ceiling."""
    at = np.where(first_read > threshold, 0.2, np.nan)  # nan read (caller resumed) compares False
    at[np.isnan(at) & (pause_s > CEILING_S)] = CEILING_S
    return at


def load_set(manifest: Path, reads_dir: Path, name: str, models: tuple[str, ...],
             delays: tuple[float, ...] = ENGINE_READS) -> tuple[np.ndarray, np.ndarray, dict]:
    pauses = [r for r in (json.loads(l) for l in open(manifest) if l.strip()) if r["event"] == "pause" and clean(r)]
    pause_s = np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in pauses])
    end_of_turn = np.array([bool(r["end_of_turn"]) for r in pauses])
    reads = {m: {} for m in models}
    for delay in delays:
        moved = [i for i, r in enumerate(pauses) if later(r, delay) is not None]
        stored = np.load(reads_dir / f"{name}-{delay:g}.npz")
        for m in models:
            column = np.full(len(pauses), np.nan)
            column[moved] = stored[m]
            reads[m][delay] = column
    return pause_s, end_of_turn, reads


def grid(pause_s: np.ndarray, end_of_turn: np.ndarray, reads: dict) -> dict[tuple[float, float], dict]:
    """Every (level, slope): the evidence is computed once per slope and every level is read off its running maximum
    (the first moment the evidence reaches a level is the first moment its running maximum does). Same as calling
    `rule_replies` per pair, about 100 times faster."""
    out = {}
    for b in SLOPES:
        moments, z = evidence(pause_s, reads, b, CEILING_S)
        hit = np.maximum.accumulate(z, axis=1)[:, :, None] >= LEVELS[None, None, :]
        at = np.where(hit.any(1), moments[hit.argmax(1)], np.nan)
        at[np.isnan(at) & (pause_s[:, None] > CEILING_S)] = CEILING_S
        for j, level in enumerate(LEVELS):
            out[(float(level), float(b))] = outcome(at[:, j], end_of_turn, CEILING_S)
    return out


def choose(grids: dict[str, dict], limits: dict[str, float], names: list[str]) -> tuple[float, float] | None:
    """Fastest mean reply over `names` among settings that cut in no more than Smart Turn on every one of them."""
    ok = [k for k in next(iter(grids.values())) if all(grids[n][k]["false_cutoff_rate"] <= limits[n] for n in names)]
    return min(ok, key=lambda k: np.mean([grids[n][k]["mean_delay_s"] for n in names])) if ok else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", type=Path, required=True, help="a model.replay output folder (its reads/ cache)")
    ap.add_argument("--model", default="new")
    ap.add_argument("--sets", default="perit,otospeech_task,open_yap")
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--live-slope", type=float, default=2.2974, help="the policy slope used live (calibrated scale)")
    ap.add_argument("--manifest-root", type=Path, default=Path("training/data/manifests"))
    args = ap.parse_args()
    T, names = args.temperature, args.sets.split(",")
    data = {n: load_set(args.manifest_root / n / "val.jsonl", args.replay / "reads", n, (args.model, "Smart Turn")) for n in names}
    rows, grids, limits = {}, {}, {}
    for n, (pause_s, eot, reads) in data.items():
        st = outcome(smart_turn_engine(pause_s, reads["Smart Turn"][0.2]), eot, CEILING_S)
        live = outcome(rule_replies(pause_s, reads[args.model], 0.0, args.live_slope * T, CEILING_S), eot, CEILING_S)
        limits[n] = st["false_cutoff_rate"]
        grids[n] = grid(pause_s, eot, reads[args.model])
        rows[n] = {"pauses": int(len(pause_s)), "turn_ends": int(eot.sum()), "smart_turn_engine": st, "cuewise_live_rule": live,
                   "fixed_0.35": outcome(fixed_wait(pause_s, 0.35), eot, CEILING_S),
                   "fixed_0.7": outcome(fixed_wait(pause_s, 0.7), eot, CEILING_S)}
    for n in names:
        pick = choose(grids, limits, [o for o in names if o != n])
        rows[n]["cuewise_chosen_on_other_sets"] = None if pick is None else {"level": pick[0], "slope": pick[1], **grids[n][pick]}
    final = choose(grids, limits, names)
    result = {"model": args.model, "temperature": T, "sets": rows,
              "chosen_on_all_sets": None if final is None else {
                  "raw_level": final[0], "raw_slope": final[1],
                  "end_of_turn_threshold": round(float(1 / (1 + np.exp(-final[0] / T))), 4),
                  "silence_slope": round(final[1] / T, 4),
                  "by_set": {n: grids[n][final] for n in names}}}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
