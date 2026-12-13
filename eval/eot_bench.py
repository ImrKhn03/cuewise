"""Where a turn model stands on LiveKit's public end-of-turn table (eot-bench), scored by that benchmark's rules.

    PYTHONPATH=training:python .venv-train/bin/python eval/eot_bench.py \
        --manifest training/data/manifests/eot_bench_en/test.jsonl --out run.json --base "Smart Turn v3.2" \
        --model "Smart Turn v3.2=smart-turn-v3.2" --model "Cuewise=runs/release-v0.8/cuewise-v0.8.int8.onnx"

The rules, re-implemented from the benchmark's metrics module (https://github.com/livekit/eot-bench): every silence
in a caller's turn is a mid-turn pause ("hold") or the end of the turn. A model gives one score per silence, heard
0.2 s into it. A host then has three settings: a threshold (the model "fires" when its score is above it), an action
delay (the host acts no sooner than this into the silence) and a timeout (the host ends the turn then anyway).

    a hold is cut off    when it outlasts the timeout, or the model fired and it outlasts the action delay
    a turn end waits     the action delay when the model fired, the timeout when it did not

Holds of 0.2 to 5 s count. Every setting on the benchmark's grid is tried, on this same data, for every model
alike, and four numbers are read off: the fewest cut-offs among settings whose mean wait is at most 300 ms and
600 ms, and the shortest mean wait among settings that cut off at most 5% and 10% of holds.

This is not LiveKit's tool. It reproduces the published Smart Turn v3.2 row (46.8%, 22.9%, 1384 ms, 956 ms) to
within 0.1 points; a number meant for publication should still come from the benchmark's own harness.
The manifest is the one `training/prepare_eot_bench.py` writes (clip_end is 0.2 s into each silence).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

THRESHOLDS = np.round(np.arange(0, 1.0001, 0.01), 2)
DELAYS = np.round(np.arange(0.2, 1.0001, 0.1), 1)
TIMEOUTS = np.round(np.arange(1.0, 3.5001, 0.5), 1)
SETTINGS = [(delay, timeout) for delay in DELAYS for timeout in TIMEOUTS if timeout >= delay - 1e-9]
MIN_HOLD_S, MAX_HOLD_S, EPS = 0.2, 5.0, 1e-9
WAIT_BUDGETS_S, CUT_BUDGETS = (0.3, 0.6), (0.05, 0.10)
NUMBERS = ("cutoffs_at_300ms", "cutoffs_at_600ms", "wait_at_5pct_s", "wait_at_10pct_s")


def counted(duration: np.ndarray, turn_end: np.ndarray) -> np.ndarray:
    """The mid-turn pauses the benchmark counts."""
    return ~turn_end & (duration >= MIN_HOLD_S - EPS) & (duration <= MAX_HOLD_S + EPS)


def standing(score: np.ndarray, duration: np.ndarray, turn_end: np.ndarray, weight: np.ndarray | None = None) -> dict:
    """The four numbers for one model. `weight`: how often each silence counts (resampling)."""
    w = np.ones(len(score)) if weight is None else weight
    hold = counted(duration, turn_end)
    fired_holds = (score[hold][None, :] > THRESHOLDS[:, None]) * w[hold][None, :]
    fired_ends = ((score[turn_end][None, :] > THRESHOLDS[:, None]) * w[turn_end][None, :]).sum(1) / w[turn_end].sum()
    cut, wait = np.zeros((len(THRESHOLDS), len(SETTINGS))), np.zeros((len(THRESHOLDS), len(SETTINGS)))
    for k, (delay, timeout) in enumerate(SETTINGS):
        timed_out = duration[hold] > timeout + EPS
        by_model = ((duration[hold] > delay + EPS) & ~timed_out).astype(np.float64)
        cut[:, k] = ((w[hold] * timed_out).sum() + fired_holds @ by_model) / w[hold].sum()
        wait[:, k] = fired_ends * delay + (1 - fired_ends) * timeout
    best = lambda values, allowed: float(values[allowed].min()) if allowed.any() else None
    return {"cutoffs_at_300ms": best(cut, wait <= WAIT_BUDGETS_S[0] + EPS), "cutoffs_at_600ms": best(cut, wait <= WAIT_BUDGETS_S[1] + EPS),
            "wait_at_5pct_s": best(wait, cut <= CUT_BUDGETS[0] + EPS), "wait_at_10pct_s": best(wait, cut <= CUT_BUDGETS[1] + EPS)}


def differences(scores: dict[str, np.ndarray], base: str, duration: np.ndarray, turn_end: np.ndarray, sessions: list[str],
                draws: int = 300, seed: int = 20261213) -> dict[str, dict]:
    """Each model's numbers minus the base's, with 95% intervals from resampling conversations."""
    _, index = np.unique(np.array(sessions), return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = [np.bincount(rng.integers(0, index.max() + 1, index.max() + 1), minlength=index.max() + 1)[index].astype(np.float64)
               for _ in range(draws)]
    resampled = {name: [standing(p, duration, turn_end, w) for w in weights] for name, p in scores.items()}
    out = {}
    for name in scores:
        if name == base:
            continue
        out[name] = {}
        for number in NUMBERS:
            gaps = [m[number] - b[number] for m, b in zip(resampled[name], resampled[base]) if m[number] is not None and b[number] is not None]
            out[name][number] = [round(float(np.percentile(gaps, q)), 4) for q in (2.5, 97.5)] if gaps else None
    return out


def read_scores(rows: list[dict], models: dict[str, str], data_dir: Path) -> dict[str, np.ndarray]:
    """Each model's end-of-turn score for every silence, through the runtime, from the audio up to 0.2 s into it."""
    from cuewise import Cuewise
    from model.data import read_parquet_clip
    loaded = {name: Cuewise.load(path) for name, path in models.items()}
    scores = {name: np.zeros(len(rows)) for name in models}
    for i, row in enumerate(rows):
        audio = read_parquet_clip(data_dir / row["audio_path"], row["audio_row"])[: int(round(row["clip_end"] * 16_000))]
        for name, model in loaded.items():
            scores[name][i] = model.predict(audio).end_of_turn
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", action="append", required=True, help="NAME=model file or registered name; repeat")
    parser.add_argument("--base", default=None, help="the model the others are compared with")
    parser.add_argument("--data-dir", default="training/data")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.manifest) if line.strip()]
    models = dict(spec.split("=", 1) for spec in args.model)
    duration = np.array([row["pause_s"] for row in rows], dtype=np.float64)
    turn_end = np.array([bool(row["end_of_turn"]) for row in rows])
    scores = read_scores(rows, models, Path(args.data_dir))
    report = {"manifest": args.manifest, "holds_counted": int(counted(duration, turn_end).sum()), "turn_ends": int(turn_end.sum()),
              "models": {name: standing(p, duration, turn_end) for name, p in scores.items()}}
    if args.base:
        report["minus_" + args.base] = differences(scores, args.base, duration, turn_end, [row["session"] for row in rows])
    Path(args.out).write_text(json.dumps(report, indent=2))
    for name, numbers in report["models"].items():
        shown = lambda value, unit: "–" if value is None else (f"{value:.1%}" if unit == "%" else f"{value * 1000:.0f} ms")
        print(f"{name:<28} cut-offs at 300 ms {shown(numbers['cutoffs_at_300ms'], '%'):>6}, at 600 ms {shown(numbers['cutoffs_at_600ms'], '%'):>6}; "
              f"wait at 5% {shown(numbers['wait_at_5pct_s'], 'ms'):>8}, at 10% {shown(numbers['wait_at_10pct_s'], 'ms'):>8}")


if __name__ == "__main__":
    main()
