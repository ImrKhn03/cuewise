"""Weight-space search judged the way our engine runs the models. No network training: candidates are trained checkpoints
already on disk and arithmetic on them (scaling, extrapolating, adding and subtracting task vectors).

Score of a candidate (lower is better): read its end-of-turn head at the engine's asking moments (0.2, 0.5, 0.8 and
1.2 s into each pause) on the validation calls, give it the reply rule (threshold, silence slope) that replies
fastest while cutting in no more often than Smart Turn does in the engine on EVERY call set, and take the mean
reply delay over the sets (`model.live_rule`). Each set's held-out figure uses the rule chosen on the other sets.

Audio features are computed once and kept in memory; every candidate is one forward pass over them. Results are
appended to <out>/results.jsonl, so a stage can be stopped and run again.

    PYTHONPATH=training .venv-train/bin/python -m model.live_search --replay runs/replay-v7 --out runs/live-search \
        --stage existing          # every runs/*/best.pt
        --stage scale --from runs/ws-v7-final/best.pt --base runs/v4-phone/start.pt
        --stage greedy --from <state.pt> --base runs/v4-phone/start.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import live_rule as L
from . import weightspace as W
from .data import PauseDataset
from .network import CuewiseNet
from .replay import curve, delay_at, model_replies, outcome, rule_replies
from .train import collate, pick_device

SETS = ("perit", "otospeech_task", "open_yap")
# Any voice stack: read the model at every moment, reply when P(end of turn) reaches the stack's threshold, fall back
# after 3 s (Pipecat- and LiveKit-like); the delay at 5, 10 and 15% false cut-offs, each model at its own threshold.
GENERAL_READS, GENERAL_CEILING, GENERAL_RATES = (0.2, 0.5, 0.8, 1.2, 1.6, 2.0), 3.0, (0.05, 0.10, 0.15)


def general_delay(pause_s: np.ndarray, eot: np.ndarray, reads: dict) -> float:
    points = curve([{"setting": float(t), **outcome(model_replies(pause_s, reads, float(t), GENERAL_CEILING), eot, GENERAL_CEILING)}
                    for t in np.linspace(0.02, 0.99, 98)])
    return float(np.mean([delay_at(points, r) or GENERAL_CEILING for r in GENERAL_RATES]))
FRESH = ("continue_head", "floor_head", "complete_head", "echo_head", "skills")  # heads that did not start from the base


class Bench:
    """Validation pauses, their features at every engine read, and Smart Turn's engine limits."""

    def __init__(self, replay: Path, manifest_root: Path, data_dir: Path, device: torch.device, workers: int = 3,
                 half: bool = False):
        self.device, self.half, self.sets, self.features, self.slices, self.limits, self.smart_turn = device, half, {}, [], {}, {}, {}
        start = 0
        self.smart_turn_general = {}
        for n in SETS:
            pause_s, eot, reads = L.load_set(manifest_root / n / "val.jsonl", replay / "reads", n, ("Smart Turn",), GENERAL_READS)
            moved = {d: ~np.isnan(reads["Smart Turn"][d]) for d in GENERAL_READS}
            self.sets[n] = (pause_s, eot, moved)
            st = outcome(L.smart_turn_engine(pause_s, reads["Smart Turn"][0.2]), eot, L.CEILING_S)
            self.limits[n], self.smart_turn[n] = st["false_cutoff_rate"], st
            self.smart_turn_general[n] = general_delay(pause_s, eot, reads["Smart Turn"])
            for d in GENERAL_READS:
                data = PauseDataset(replay / "reads" / f"{n}-{d:g}.jsonl", data_dir, clean_only=False)
                for batch in DataLoader(data, batch_size=64, num_workers=workers, collate_fn=collate):
                    self.features.append(batch["input_features"].to(torch.float16))
                self.slices[(n, d)] = (start, start + len(data))
                start += len(data)
                assert len(data) == int(moved[d].sum()), (n, d)
        self.features = torch.cat(self.features)

    @torch.no_grad()
    def reads(self, state: dict) -> dict[str, dict[float, np.ndarray]]:
        model = CuewiseNet(complete_head=any(k.startswith("complete_head.") for k in state))
        model.load_state_dict({k: v for k, v in state.items() if k in model.state_dict()}, strict=False)
        dtype = torch.float16 if self.half else torch.float32  # half: ~2x faster on the Mac GPU, same ranking
        model.to(self.device, dtype).eval()
        out = []
        for i in range(0, len(self.features), 64):
            x = self.features[i:i + 64].to(self.device, dtype)
            out.append(torch.sigmoid(model(x)["end_of_turn"].float()).cpu().numpy())
        p = np.concatenate(out)
        result = {}
        for n, (pause_s, _, moved) in self.sets.items():
            result[n] = {}
            for d in GENERAL_READS:
                column = np.full(len(pause_s), np.nan)
                a, b = self.slices[(n, d)]
                column[moved[d]] = p[a:b]
                result[n][d] = column
        return result

    def score(self, state: dict) -> dict:
        reads = self.reads(state)
        engine = {n: {d: reads[n][d] for d in L.ENGINE_READS} for n in SETS}
        grids = {n: L.grid(self.sets[n][0], self.sets[n][1], engine[n]) for n in SETS}
        general = {n: general_delay(self.sets[n][0], self.sets[n][1], reads[n]) for n in SETS}
        pick = L.choose(grids, self.limits, list(SETS))
        held = {}
        for n in SETS:
            other = L.choose(grids, self.limits, [o for o in SETS if o != n])
            held[n] = None if other is None else grids[n][other]
        return {"score": None if pick is None else float(np.mean([grids[n][pick]["mean_delay_s"] for n in SETS])),
                "rule": pick, "by_set": None if pick is None else {n: grids[n][pick] for n in SETS},
                "held_out_delay": float(np.mean([held[n]["mean_delay_s"] for n in SETS])) if all(held.values()) else None,
                "held_out_cutoff_over": sum(held[n]["false_cutoff_rate"] > self.limits[n] + 1e-9 for n in SETS if held[n]),
                "held_out": held, "general_delay": float(np.mean(list(general.values()))), "general_by_set": general}


def done(out: Path) -> dict[str, dict]:
    path = out / "results.jsonl"
    return {r["name"]: r for r in (json.loads(l) for l in open(path))} if path.exists() else {}


def record(out: Path, name: str, result: dict, began: float) -> None:
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps({"name": name, **result}) + "\n")
    s = result["score"]
    print(f"{name:<44} engine {'-' if s is None else f'{s:.3f}'} s  held-out {result['held_out_delay'] or float('nan'):.3f} s "
          f"(over Smart Turn's cut-offs on {result['held_out_cutoff_over']} sets)  general {result.get('general_delay', float('nan')):.3f} s  "
          f"{round(time.time() - began)} s", flush=True)


def body_vector(base: dict, tuned: dict) -> dict:
    return W.task_vector(base, tuned, skip=FRESH)


def with_body(base: dict, heads_from: dict, change: dict) -> dict:
    """base + change on the shared body; every tensor the change does not cover comes from heads_from."""
    state = dict(heads_from)
    state.update(W.apply({k: base[k] for k in change}, change))
    return state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", type=Path, default=Path("runs/replay-v7"))
    ap.add_argument("--out", type=Path, default=Path("runs/live-search"))
    ap.add_argument("--stage", choices=("existing", "scale", "greedy", "all"), required=True)
    ap.add_argument("--from", dest="start", type=Path)
    ap.add_argument("--base", type=Path, default=Path("runs/v4-phone/start.pt"))
    ap.add_argument("--scales", default="0.5,0.7,0.85,1.0,1.15,1.3,1.5,1.75,2.0")
    ap.add_argument("--steps", default="-0.3,0.3")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--pool", default="cv-perit-0,echo-v1,exp-merge-joint,exp-merge-oto,exp-merge-perit,exp-teach-student,hf-final,"
                    "hf-final-echo,hf-floor2,hf-v8,v0-ami,v2-ami-icsi-st,v3-complete,v3-pilot,v4-phone,v6-calls,v7-repair2,v8-ladder",
                    help="trained runs (not merges) whose changes the greedy stage may add or subtract")
    ap.add_argument("--min-gain", type=float, default=0.01, help="seconds a greedy step must save, in and out of sample")
    ap.add_argument("--workers", type=int, default=1, help="audio-loading processes (each holds memory)")
    ap.add_argument("--half", action="store_true", help="half precision on the GPU (check against a full-precision score)")
    ap.add_argument("--only", default="", help="existing stage: comma-separated run names to score (default: every run)")
    ap.add_argument("--check", default="", help="a run already scored in full precision: rescore it first and print both")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    began, device = time.time(), pick_device("auto")
    bench = Bench(args.replay, Path("training/data/manifests"), Path("training/data"), device, workers=args.workers, half=args.half)
    print(f"features ready: {len(bench.features)} reads in {round(time.time() - began)} s; Smart Turn engine cut-offs "
          + ", ".join(f"{n} {bench.limits[n]:.1%}" for n in SETS)
          + f"; Smart Turn general delay {np.mean(list(bench.smart_turn_general.values())):.3f} s "
          + str({n: round(v, 3) for n, v in bench.smart_turn_general.items()}), flush=True)
    seen = done(args.out)
    if args.check:
        again = bench.score(torch.load(f"runs/{args.check}/best.pt", map_location="cpu"))
        before = seen.get(f"existing:{args.check}", {})
        print(f"precision check {args.check}: score {before.get('score')} -> {again['score']}, held-out "
              f"{before.get('held_out_delay')} -> {again['held_out_delay']}, rule {before.get('rule')} -> {again['rule']}", flush=True)
    rank = lambda r: (r["held_out_cutoff_over"], r["held_out_delay"] if r["held_out_delay"] is not None else 9.0)
    if args.stage in ("existing", "all"):
        only = [r for r in args.only.split(",") if r]
        for path in sorted(glob.glob("runs/*/best.pt")):
            if only and Path(path).parent.name not in only:
                continue
            name = f"existing:{Path(path).parent.name}"
            if name not in seen:
                seen[name] = bench.score(torch.load(path, map_location="cpu"))
                record(args.out, name, seen[name], began)
        if args.stage == "existing":
            return
        eligible = [k for k in seen if k.startswith("existing:") and (not only or k.split(":", 1)[1] in only)]
        winner = min(eligible, key=lambda k: rank(seen[k]))
        args.start = Path("runs") / winner.split(":", 1)[1] / "best.pt"
        print(f"best existing build: {winner} ({rank(seen[winner])})", flush=True)
    base, start = torch.load(args.base, map_location="cpu"), torch.load(args.start, map_location="cpu")
    tau = body_vector(base, start)
    if args.stage in ("scale", "all"):
        scored = {}
        for s in map(float, args.scales.split(",")):
            name = f"scale:{args.start.parent.name}x{s:g}"
            if name not in seen:
                seen[name] = bench.score(with_body(base, start, W.scaled(tau, s)))
                record(args.out, name, seen[name], began)
            scored[s] = seen[name]
        if args.stage == "scale":
            return
        s_best = min(scored, key=lambda s: rank(scored[s]))
        start = with_body(base, start, W.scaled(tau, s_best))
        torch.save(start, args.out / "scale-best.pt")
        print(f"best scale: x{s_best:g} ({rank(scored[s_best])})", flush=True)
        args.start = args.out / "scale-best.pt"
    # greedy: add or subtract other runs' changes to the starting build, one at a time, while it keeps paying off
    pool = {run: f"runs/{run}/best.pt" for run in args.pool.split(",") if Path(f"runs/{run}/best.pt").exists()}
    current, label = start, args.start.stem if args.start.parent == args.out else args.start.parent.name
    best = seen.get(f"greedy:{label}") or bench.score(current)
    if f"greedy:{label}" not in seen:
        record(args.out, f"greedy:{label}", best, began)
    for _ in range(args.rounds):
        step_best = None
        for run, path in pool.items():
            vec = body_vector(base, torch.load(path, map_location="cpu"))
            if not vec:
                continue
            for s in map(float, args.steps.split(",")):
                name = f"greedy:{label}+{s:g}*{run}"
                result = seen.get(name)
                if result is None:
                    result = bench.score(with_body(base, current, W.combine([body_vector(base, current), W.scaled(vec, s)])))
                    record(args.out, name, result, began)
                if result["score"] is None or result["held_out_delay"] is None:
                    continue
                if (result["score"] <= best["score"] - args.min_gain and result["held_out_delay"] <= best["held_out_delay"] - args.min_gain
                        and result["held_out_cutoff_over"] <= best["held_out_cutoff_over"]
                        and result["general_delay"] <= best["general_delay"] + 0.005):  # no worse on other voice stacks
                    if step_best is None or result["score"] < step_best[0]["score"]:
                        step_best = (result, name, vec, s)
        if step_best is None:
            print("greedy: no step pays off; stopping", flush=True)
            break
        best, label = step_best[0], step_best[1].split(":", 1)[1]
        current = with_body(base, current, W.combine([body_vector(base, current), W.scaled(step_best[2], step_best[3])]))
        torch.save(current, args.out / "greedy-best.pt")
        print(f"greedy: kept {label}: score {best['score']:.3f} s, held-out {best['held_out_delay']:.3f} s", flush=True)


if __name__ == "__main__":
    main()
