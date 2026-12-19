"""Replay a voice agent's end-of-turn decisions on recorded pauses: how soon does it reply, how often does it cut in?

    PYTHONPATH=training:python .venv-train/bin/python -m model.replay --sets perit,otospeech_task,open_yap \
        --models best=runs/ws-calls-wise/best.pt --out runs/replay-best

Every pause of a two-person validation set is a moment where an agent could start to reply. Three kinds of agent:

- fixed wait: reply once the caller has been silent for W seconds (what a voice activity detector alone does);
- a model: read the model at READS_S seconds into the silence (while the caller is still silent) and reply at the
  first read where P(end of turn) reaches a threshold; reply anyway after CEILING_S of silence;
- a model "+ silence": reply at the first moment where log-odds(latest read) + b x seconds of silence reaches a
  threshold (the runtime's reply rule, `Policy.silence_slope`). b = 0 is the model alone; a very large b is a fixed
  wait. For each set, b is the value that does best on the OTHER sets, so nothing is tuned on the set reported;
  `--slopes` fixes it instead (required for a look at a test split, which is logged in runs/test-ledger.jsonl);
- Smart Turn is always included as a model, read the same way.

A reply during a pause after which the same person went on speaking is a false cut-off. For pauses that did end
the turn, the reply delay is the silence before the reply. Sweeping W or the threshold gives each agent a curve
of delay against false cut-offs; the report compares the delays at equal false cut-off rates. Pauses inside a turn that outlast the ceiling are
cut into by every agent, which sets the lowest rate any of them can reach.
Writes report.json and report.md; model outputs are cached in <out>/reads/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PauseDataset, clean
from .network import CuewiseNet, load_checkpoint
from .integrity import SplitGuard, dataset_key, fingerprint, input_version, sha
from .train import collate, pick_device
from .warm_start import load_smart_turn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_derived import later  # noqa: E402  (the same "read a little into the silence" as the training sets)

READS_S = (0.2, 0.5, 0.8, 1.2, 1.6, 2.0)
CEILING_S = 3.0
RATES = (0.05, 0.10, 0.15, 0.20, 0.30)
SLOPES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0, 14.0)  # b: log-odds a second of silence adds
STEP_S = 0.05                                                  # the "+ silence" agent may reply every 50 ms
SMART_TURN = Path.home() / ".cache/cuewise/smart-turn-v3.2-gpu.onnx"


def fixed_wait(pause_s: np.ndarray, wait: float) -> np.ndarray:
    """When a fixed-wait agent replies in each pause (nan: the caller resumed first)."""
    return np.where(pause_s > wait, wait, np.nan)


def model_replies(pause_s: np.ndarray, reads: dict[float, np.ndarray], threshold: float, ceiling: float = CEILING_S) -> np.ndarray:
    """When a model-driven agent replies: the first read at or over the threshold, else the ceiling (nan: neither).
    reads[d] is P(end of turn) read d seconds into each pause, nan where the caller had resumed by then."""
    at = np.full(len(pause_s), np.nan)
    for delay in sorted(d for d in reads if d < ceiling):
        hit = np.isnan(at) & (reads[delay] >= threshold)  # nan compares False
        at[hit] = delay
    at[np.isnan(at) & (pause_s > ceiling)] = ceiling
    return at


def evidence(pause_s: np.ndarray, reads: dict[float, np.ndarray], slope: float, ceiling: float = CEILING_S) -> tuple[np.ndarray, np.ndarray]:
    """(moments, [pause, moment]): log-odds of the latest read + slope x seconds of silence, every STEP_S from the first
    read to the ceiling; -inf before the first read and once the caller has resumed."""
    moments = np.round(np.arange(min(reads), ceiling, STEP_S), 2)
    logits = np.full((len(pause_s), len(moments)), np.nan)
    for delay in sorted(reads):
        p = np.clip(reads[delay], 1e-4, 1 - 1e-4)
        logits[:, moments >= delay] = np.log(p / (1 - p))[:, None]
    silent = pause_s[:, None] > moments[None, :]
    return moments, np.where(silent & np.isfinite(logits), logits + slope * moments[None, :], -np.inf)


def rule_replies(pause_s: np.ndarray, reads: dict[float, np.ndarray], level: float, slope: float, ceiling: float = CEILING_S) -> np.ndarray:
    """When a "+ silence" agent replies: the first moment the evidence reaches `level`, else the ceiling (nan: neither)."""
    moments, z = evidence(pause_s, reads, slope, ceiling)
    hit = z >= level
    at = np.where(hit.any(1), moments[hit.argmax(1)], np.nan)
    at[np.isnan(at) & (pause_s > ceiling)] = ceiling
    return at


def rule_curve(pause_s: np.ndarray, end_of_turn: np.ndarray, reads: dict[float, np.ndarray], slope: float, ceiling: float = CEILING_S) -> list[dict]:
    _, z = evidence(pause_s, reads, slope, ceiling)
    levels = np.quantile(z[np.isfinite(z)], np.linspace(0.0, 1.0, 160)) if np.isfinite(z).any() else [0.0]
    return curve([{"setting": float(level), **outcome(rule_replies(pause_s, reads, float(level), slope, ceiling), end_of_turn, ceiling)}
                  for level in levels])


def pick_slopes(curves: dict[str, dict[float, list[dict]]], rate: float = 0.10, ceiling: float = CEILING_S) -> tuple[dict[str, float], float]:
    """curves[set][slope] of one model -> (for each set, the slope that does best on the other sets; the slope that does
    best on all of them). Best: the lowest mean over the sets of the delay at no more than `rate` false cut-offs."""
    slopes = list(next(iter(curves.values())))
    cost = lambda names, b: float(np.mean([delay_at(curves[n][b], rate) or ceiling for n in names]))
    overall = min(slopes, key=lambda b: cost(list(curves), b))
    return {name: min(slopes, key=lambda b: cost([n for n in curves if n != name], b)) for name in curves}, overall


def outcome(replied_at: np.ndarray, end_of_turn: np.ndarray, ceiling: float = CEILING_S) -> dict:
    """False cut-offs among the pauses inside a turn; reply delay on the pauses that ended one (capped at the ceiling
    when the agent never replied)."""
    replied = ~np.isnan(replied_at)
    delays = np.where(replied, replied_at, ceiling)[end_of_turn]
    return {"false_cutoff_rate": float((replied & ~end_of_turn).sum() / max(1, (~end_of_turn).sum())),
            "mean_delay_s": float(delays.mean()), "p90_delay_s": float(np.percentile(delays, 90))}


def curve(points: list[dict]) -> list[dict]:
    """Points sorted by false cut-off rate, keeping only those no other point beats on both counts."""
    best, kept = np.inf, []
    for point in sorted(points, key=lambda p: (p["false_cutoff_rate"], p["mean_delay_s"])):
        if point["mean_delay_s"] < best:
            kept.append(point); best = point["mean_delay_s"]
    return kept


def delay_at(points: list[dict], rate: float) -> float | None:
    """The shortest mean delay an agent reaches with at most `rate` false cut-offs."""
    allowed = [p["mean_delay_s"] for p in points if p["false_cutoff_rate"] <= rate]
    return min(allowed) if allowed else None


def agents(pause_s: np.ndarray, end_of_turn: np.ndarray, reads: dict[str, dict[float, np.ndarray]], ceiling: float = CEILING_S) -> dict[str, list[dict]]:
    out = {"fixed wait": curve([{"setting": float(w), **outcome(fixed_wait(pause_s, w), end_of_turn, ceiling)}
                                for w in np.arange(0.2, 3.01, 0.05)])}
    for name, by_delay in reads.items():
        out[name] = curve([{"setting": float(t), **outcome(model_replies(pause_s, by_delay, t, ceiling), end_of_turn, ceiling)}
                           for t in np.linspace(0.02, 0.99, 98)])
    return out


def table(curves: dict[str, list[dict]]) -> dict[str, dict[str, float | None]]:
    return {name: {f"{rate:.0%}": delay_at(points, rate) for rate in RATES} for name, points in curves.items()}


@torch.no_grad()
def read_models(models: dict[str, CuewiseNet], manifest: Path, data_dir: Path, device: torch.device, workers: int) -> dict[str, np.ndarray]:
    loader = DataLoader(PauseDataset(manifest, data_dir, clean_only=False), batch_size=32, num_workers=workers, collate_fn=collate)
    out: dict[str, list] = {name: [] for name in models}
    for name in models:
        if name != "Smart Turn":
            out[name + ":continue"] = []
    if not len(loader.dataset):
        return {name: np.empty(0, np.float32) for name in out}
    for batch in loader:
        features = batch["input_features"].to(device)
        for name, model in models.items():
            logits = model(features)
            out[name].append(torch.sigmoid(logits["end_of_turn"].float()).cpu().numpy())
            if name != "Smart Turn":
                out[name + ":continue"].append(torch.sigmoid(logits["will_continue"].float()).cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in out.items()}


def cache_identity(pauses, root: Path, models: dict[str, Path]) -> dict:
    return {"version": input_version("replay", "warm_start"),
            "dataset": dataset_key(pauses, root),
            "models": {name: {"path": str(path.resolve()), "sha256": sha(path)} for name, path in models.items()}}


def load_reads(cache: Path, identity: dict, records: list[dict]) -> dict:
    """A legacy or changed cache cannot be used even when clip counts still match."""
    expected = fingerprint(identity, records)
    with np.load(cache, allow_pickle=False) as archive:
        if "_key" not in archive or archive["_key"].item() != expected:
            raise ValueError(f"stale replay cache {cache}. Regenerate with model.replay")
        return {name: archive[name] for name in archive.files if name != "_key"}


def markdown(result: dict) -> str:
    lines = ["# Reply delay at equal false cut-off rates", "",
             f"Mean silence before the agent replies to a finished turn, in seconds. Models are read {', '.join(f'{d:g}' for d in READS_S)} s "
             f"into the silence; every agent replies after {result['ceiling_s']:g} s at the latest.", ""]
    if result.get("slopes_all_sets") or result.get("slopes_given"):
        lines += ["An agent marked \"+ silence\" replies once log-odds(score) + b × seconds of silence reaches a threshold. "
                  + ("b was fixed beforehand." if result.get("slopes_given") else
                     "For each set, b is the value that does best on the other sets. Best over all sets: "
                     + ", ".join(f"{m} {b:g}" for m, b in result["slopes_all_sets"].items()) + "."), ""]
    for name, part in result["sets"].items():
        lines += [f"## {name}: {part['pauses']} pauses, {part['turn_ends']} ended the turn", ""]
        if part.get("slopes"):
            lines += ["b: " + ", ".join(f"{m} {b:g}" for m, b in part["slopes"].items()), ""]
        lines += [
"| Agent | " + " | ".join(f"≤ {rate:.0%} false cut-offs" for rate in RATES) + " |", "|---|" + "---|" * len(RATES)]
        for agent, row in part["delay_s"].items():
            lines.append(f"| {agent} | " + " | ".join("not reached" if v is None else f"{v:.2f}" for v in row.values()) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sets", required=True, help="two-person sets, comma-separated; their val.jsonl is replayed")
    parser.add_argument("--split", default="val", choices=("val", "test"), help="test: one logged look, with --slopes")
    parser.add_argument("--slopes", default=None, help="model=b, comma-separated: fixed slopes for the '+ silence' agents")
    parser.add_argument("--models", required=True, help="name=checkpoint, comma-separated")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-dir", default="training/data", type=Path)
    parser.add_argument("--manifest-root", default="training/data/manifests", type=Path)
    parser.add_argument("--ceiling", type=float, default=CEILING_S)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    given = {name: float(b) for name, b in (item.split("=") for item in args.slopes.split(","))} if args.slopes else None
    if args.split == "test" and given is None:
        parser.error("a look at a test split needs --slopes: nothing is chosen on it")
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    base = CuewiseNet(); load_smart_turn(base, SMART_TURN)
    paths = {name: Path(path).expanduser() for name, path in (item.split("=", 1) for item in args.models.split(","))}
    if any(name in ("Smart Turn", "_key") or name.endswith(":continue") for name in paths):
        parser.error("reserved replay model name")
    models = {"Smart Turn": base, **{name: load_checkpoint(path) for name, path in paths.items()}}
    models = {name: model.eval().to(device) for name, model in models.items()}
    (args.out / "reads").mkdir(parents=True, exist_ok=True)
    result: dict = {"mode": "end-of-turn curves only, use model.live_rule for runtime decisions", "ceiling_s": args.ceiling, "reads_s": list(READS_S), "split": args.split, "sets": {}}
    tag = "" if args.split == "val" else f"-{args.split}"
    loaded: dict[str, tuple] = {}
    for name in args.sets.split(","):
        with open(args.manifest_root / name / f"{args.split}.jsonl") as handle:
            pauses = [r for r in (json.loads(line) for line in handle if line.strip()) if r["event"] == "pause" and clean(r)]
        guard = SplitGuard(pauses)
        for path in paths.values():
            guard.checkpoint(path)
        identity = cache_identity(pauses, args.data_dir, {"Smart Turn": SMART_TURN, **paths})
        metadata = args.out / "reads" / f"{name}{tag}.meta.json"
        metadata.write_text(json.dumps(identity, indent=2))
        pause_s = np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in pauses])
        end_of_turn = np.array([bool(r["end_of_turn"]) for r in pauses])
        reads: dict[str, dict[float, np.ndarray]] = {model: {} for model in models}
        for delay in READS_S:
            moved = [(i, m) for i, r in enumerate(pauses) if (m := later(r, delay)) is not None]
            cache = args.out / "reads" / f"{name}{tag}-{delay:g}.npz"
            manifest = cache.with_suffix(".jsonl")
            records = [m for _, m in moved]
            try:
                stored = load_reads(cache, identity, records)
            except (FileNotFoundError, ValueError):
                manifest.write_text("".join(json.dumps(m) + "\n" for m in records))
                stored = read_models(models, manifest, args.data_dir, device, args.workers)
                np.savez(cache, _key=fingerprint(identity, records), **stored)
                print("read", name, delay, len(moved), flush=True)
            for model in models:
                column = np.full(len(pauses), np.nan); column[[i for i, _ in moved]] = stored[model]
                reads[model][delay] = column
        loaded[name] = (pause_s, end_of_turn, reads)
    slopes: dict[str, dict[str, float]] = {name: dict(given or {}) for name in loaded}  # [set][model]
    if given is not None:
        result["slopes_given"] = given
    elif len(loaded) > 1:
        result["slopes_all_sets"] = {}
        for model in models:
            by_set = {name: {b: rule_curve(p, e, r[model], b, args.ceiling) for b in SLOPES} for name, (p, e, r) in loaded.items()}
            others, result["slopes_all_sets"][model] = pick_slopes(by_set, ceiling=args.ceiling)
            for name, b in others.items():
                slopes[name][model] = b
    for name, (pause_s, end_of_turn, reads) in loaded.items():
        curves = agents(pause_s, end_of_turn, reads, args.ceiling)
        for model in models:
            if model in slopes[name]:
                curves[f"{model} + silence"] = rule_curve(pause_s, end_of_turn, reads[model], slopes[name][model], args.ceiling)
        result["sets"][name] = {"pauses": len(pause_s), "turn_ends": int(end_of_turn.sum()), "slopes": slopes[name],
                                "delay_s": table(curves), "curves": curves}
    if args.split == "test":  # every look at a test split is on record
        with open(args.out.parent / "test-ledger.jsonl", "a") as ledger:
            ledger.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "run": args.out.name, "tool": "model.replay",
                                     "sets": list(loaded), "models": args.models, "slopes": given,
                                     "delay_s": {name: part["delay_s"] for name, part in result["sets"].items()}}) + "\n")
    (args.out / "report.json").write_text(json.dumps(result, indent=2))
    (args.out / "report.md").write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
