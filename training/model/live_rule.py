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
from .replay import cache_identity, load_reads, fixed_wait, outcome
from cuewise.policy import Policy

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
             delays: tuple[float, ...] = ENGINE_READS, data_dir: Path = Path("training/data")) -> tuple[np.ndarray, np.ndarray, dict]:
    pauses = [r for r in (json.loads(l) for l in open(manifest) if l.strip()) if r["event"] == "pause" and clean(r)]
    pause_s = np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in pauses])
    end_of_turn = np.array([bool(r["end_of_turn"]) for r in pauses])
    meta = reads_dir / f"{name}.meta.json"
    if not meta.exists():
        raise ValueError(f"unverified legacy cache for {name}. Regenerate with model.replay")
    identity = json.loads(meta.read_text())
    paths = {key: Path(entry["path"]) for key, entry in identity["models"].items()}
    if cache_identity(pauses, data_dir, paths) != identity:
        raise ValueError(f"changed replay inputs for {name}. Regenerate with model.replay")
    columns = (*models, *(m + ":continue" for m in models if m != "Smart Turn"))
    reads = {m: {} for m in columns}
    for delay in delays:
        moved = [(i, r2) for i, r in enumerate(pauses) if (r2 := later(r, delay)) is not None]
        records = [r for _, r in moved]
        path = reads_dir / f"{name}-{delay:g}.npz"
        stored = load_reads(path, identity, records)
        with path.with_suffix(".jsonl").open() as f:
            if [json.loads(line) for line in f if line.strip()] != records:
                raise ValueError(f"changed replay row order for {name}")
        for m in columns:
            column = np.full(len(pauses), np.nan)
            column[[i for i, _ in moved]] = stored[m]
            reads[m][delay] = column
    return pause_s, end_of_turn, reads


def deadlines(pause_s, reads, continuation, levels, slope, temperature=1.0):
    """Vectorized repeated-read policy. Round like the ONNX metadata and runtime timer.
    A new read replaces an outstanding deadline, never a reply already sent.
    The default hold threshold of 0.5 is invariant under temperature scaling.
    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    policy = Policy(reply_timeout_ms=int(CEILING_S * 1000))
    thresholds = np.array([round(float(1 / (1 + np.exp(-v / temperature))), 4) for v in levels])
    safe = np.clip(thresholds, 1e-6, 1 - 1e-6)
    targets = np.log(safe / (1 - safe))
    b = round(slope / temperature, 4)
    at = np.full((len(pause_s), len(levels)), float(policy.timeout_ms))
    for d in sorted(reads):
        now = round(d * 1000)
        raw = np.asarray(reads[d], dtype=float)[:, None]
        available = np.isfinite(raw)
        raw = np.clip(raw, 1e-15, 1 - 1e-15)
        p = 1 / (1 + np.exp(-np.log(raw / (1 - raw)) / temperature))
        clipped = np.clip(p, 1e-6, 1 - 1e-6)
        wait = (targets - np.log(clipped / (1 - clipped))) / b * 1000 if b else np.inf
        due = np.where(p >= thresholds, 0, np.ceil(wait))
        if continuation is not None:
            cont = np.asarray(continuation[d])[:, None]
            if np.any(available & ~np.isfinite(cont)):
                raise ValueError("missing will_continue score")
            due = np.maximum(due, np.where(cont >= policy.hold_threshold, policy.max_hold_ms, 0))
        at = np.where(available & (at > now), np.clip(due, now, policy.timeout_ms), at)
    return np.where(at / 1000 < pause_s[:, None], at / 1000, np.nan)


def grid(pause_s, end_of_turn, reads, continuation, temperature=1.0):
    out = {}
    for b in SLOPES:
        at = deadlines(pause_s, reads, continuation, LEVELS, b, temperature)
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
    ap.add_argument("--data-dir", type=Path, default=Path("training/data"))
    ap.add_argument("--manifest-root", type=Path, default=Path("training/data/manifests"))
    args = ap.parse_args()
    T, names = args.temperature, args.sets.split(",")
    data = {n: load_set(args.manifest_root / n / "val.jsonl", args.replay / "reads", n, (args.model, "Smart Turn"), data_dir=args.data_dir) for n in names}
    rows, grids, limits = {}, {}, {}
    for n, (pause_s, eot, reads) in data.items():
        st = outcome(smart_turn_engine(pause_s, reads["Smart Turn"][0.2]), eot, CEILING_S)
        cont = reads[args.model + ":continue"]
        live = outcome(deadlines(pause_s, reads[args.model], cont, [0.0], args.live_slope * T, T)[:, 0], eot, CEILING_S)
        limits[n] = st["false_cutoff_rate"]
        grids[n] = grid(pause_s, eot, reads[args.model], cont, T)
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
