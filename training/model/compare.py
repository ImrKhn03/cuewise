"""Paired comparison of a trained checkpoint with its starting point (Smart Turn v3.2) on held-out test splits.

    PYTHONPATH=training:python .venv-train/bin/python -m model.compare --run runs/v0-ami --checkpoint best.pt \
        --sets ami,icsi,smart_turn

Both models score the same examples in one pass. End of turn only: it is the one head Smart Turn has. For each
set: AUROC, calibration error, and the false cut-off rate at the threshold that catches 80/90/95% of real turn
ends (each model gets its own threshold, so the comparison is at equal recall). 95% confidence intervals for the
differences come from a paired bootstrap that resamples whole sessions (or examples, when a set has fewer than
20 sessions). The starting point is the warm-started PyTorch copy, which matches the Smart Turn ONNX to 3e-6.

Writes <run>/compare-<split>.json and <run>/compare-<split>.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PauseDataset
from .metrics import expected_calibration_error
from .network import CuewiseNet, load_checkpoint
from .train import collate, pick_device
from .warm_start import load_smart_turn

RECALLS = (0.8, 0.9, 0.95)
MIN_CLUSTERS = 20


def fast_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Mann-Whitney AUROC with average ranks for ties."""
    n1 = int(labels.sum()); n0 = len(labels) - n1
    if not n1 or not n0:
        return None
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = (ends - (counts - 1) / 2.0)[inverse]
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cutoff(scores: np.ndarray, labels: np.ndarray, recall: float) -> float | None:
    if not labels.any() or labels.all():
        return None
    threshold = np.quantile(scores[labels], 1 - recall)
    return float((scores[~labels] >= threshold).mean())


def metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    return {"auroc": fast_auroc(scores, labels), "ece": expected_calibration_error(scores, labels.astype(float)),
            **{f"false_cutoff@{int(r * 100)}": cutoff(scores, labels, r) for r in RECALLS}}


def paired_bootstrap(start: np.ndarray, trained: np.ndarray, labels: np.ndarray, clusters: list[str],
                     resamples: int = 1000, seed: int = 0) -> dict:
    """95% intervals of trained-minus-start for each metric, resampling clusters with replacement."""
    rng = np.random.default_rng(seed)
    names = sorted(set(clusters))
    unit = names if len(names) >= MIN_CLUSTERS else None
    index = {n: np.flatnonzero(np.asarray(clusters) == n) for n in names} if unit else None
    keys = ["auroc", *[f"false_cutoff@{int(r * 100)}" for r in RECALLS]]
    draws = {k: [] for k in keys}
    for _ in range(resamples):
        if unit:
            rows = np.concatenate([index[n] for n in rng.choice(names, size=len(names))])
        else:
            rows = rng.integers(0, len(labels), len(labels))
        a, b, y = start[rows], trained[rows], labels[rows]
        for k in keys:
            fa, fb = (fast_auroc(a, y), fast_auroc(b, y)) if k == "auroc" else (cutoff(a, y, int(k[-2:]) / 100), cutoff(b, y, int(k[-2:]) / 100))
            if fa is not None and fb is not None:
                draws[k].append(fb - fa)
    return {"unit": "session" if unit else "example", "clusters": len(names),
            **{k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in draws.items() if v}}


@torch.no_grad()
def score_set(models: dict, manifest: Path, data_dir: Path, device, batch: int, workers: int,
              heads: dict[str, str] | None = None) -> tuple[dict, np.ndarray, list[str]]:
    """heads: which output each model is scored on (default end_of_turn)."""
    heads = heads or {}
    ds = PauseDataset(manifest, data_dir)
    keep = [i for i, r in enumerate(ds.records) if r.get("end_of_turn") is not None]
    ds.records = [ds.records[i] for i in keep]
    scores = {name: [] for name in models}
    for item in DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate):
        x = item["input_features"].to(device)
        for name, model in models.items():
            scores[name].append(torch.sigmoid(model(x)[heads.get(name, "end_of_turn")]).float().cpu().numpy())
    labels = np.array([bool(r["end_of_turn"]) for r in ds.records])
    clusters = [str(r.get("session")) for r in ds.records]
    return {k: np.concatenate(v) for k, v in scores.items()}, labels, clusters


def _pct(v):
    return "–" if v is None else f"{v * 100:.1f}%"


def markdown(result: dict) -> str:
    lines = [f"# {result['run']}: {result['checkpoint']} vs Smart Turn v3.2 ({result['split']} splits)", "",
             "End of turn only. False cut-offs: share of not-finished pauses scored at or above the threshold that catches "
             "the given share of real turn ends (each model its own threshold). Δ = trained − Smart Turn, with a 95% paired "
             "bootstrap interval.", "",
             "| Set | Examples (turn ends) | Model | AUROC | ECE | Cut-offs @80% | @90% | @95% |", "|---|---|---|---|---|---|---|---|"]
    for name, s in result["sets"].items():
        for label, key in (("Smart Turn v3.2", "start"), (result["checkpoint"], "trained")):
            m = s[key]
            lines.append(f"| {name} | {s['examples']:,} ({s['turn_ends']:,}) | {label} | {m['auroc']:.3f} | {m['ece']:.3f} | "
                         f"{_pct(m['false_cutoff@80'])} | {_pct(m['false_cutoff@90'])} | {_pct(m['false_cutoff@95'])} |")
        d, ci = s["delta"], s["ci95"]
        fmt = lambda k, pp: (f"{d[k] * 100:+.1f} pp [{ci[k][0] * 100:+.1f}, {ci[k][1] * 100:+.1f}]" if pp
                             else f"{d[k]:+.3f} [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]") if d.get(k) is not None and k in ci else "–"
        lines.append(f"| {name} | | **Δ** (by {ci['unit']}, {ci['clusters']} clusters) | {fmt('auroc', False)} | | "
                     f"{fmt('false_cutoff@80', True)} | {fmt('false_cutoff@90', True)} | {fmt('false_cutoff@95', True)} |")
    return "\n".join(lines) + "\n"


def run_comparison(run: Path, checkpoint: str, sets: str, split: str, manifest_root: str, device, workers: int = 2,
                   resamples: int = 1000, tag: str = "") -> dict:
    """Writes compare-<split><tag>.json/.md; the run report reads the untagged one (best.pt)."""
    config = json.loads((run / "config.json").read_text())
    start = CuewiseNet(); load_smart_turn(start, Path(config["warm_start"]).expanduser())
    trained = load_checkpoint(run / checkpoint)
    complete_from = {c for c in config.get("complete_from", "").split(",") if c}
    models = {"start": start.to(device).eval(), "trained": trained.to(device).eval()}
    result = {"run": run.name, "checkpoint": checkpoint, "split": split, "sets": {}}
    for name in [s for s in sets.split(",") if s]:
        manifest = Path(manifest_root) / name / f"{split}.jsonl"
        if not manifest.exists() or not manifest.stat().st_size:
            print(f"skip {name}: {manifest} is missing or empty", flush=True)
            continue
        began = time.time()
        # a set whose label means "sentence complete" is scored on the trained model's complete head
        head = "complete" if name in complete_from and trained.complete_head is not None else "end_of_turn"
        scores, labels, clusters = score_set(models, manifest, Path(config["data_dir"]), device, config.get("batch", 32), workers,
                                             {"trained": head})
        m = {k: metrics(v, labels) for k, v in scores.items()}
        result["sets"][name] = {
            "examples": int(len(labels)), "turn_ends": int(labels.sum()), "seconds": round(time.time() - began), **m,
            "delta": {k: (m["trained"][k] - m["start"][k]) if m["trained"][k] is not None and m["start"][k] is not None else None
                      for k in ("auroc", "false_cutoff@80", "false_cutoff@90", "false_cutoff@95")},
            "ci95": paired_bootstrap(scores["start"], scores["trained"], labels, clusters, resamples)}
        np.savez_compressed(run / f"compare-{split}{tag}-{name}-scores.npz", labels=labels, clusters=np.array(clusters), **scores)
        (run / f"compare-{split}{tag}.json").write_text(json.dumps(result, indent=2))
        (run / f"compare-{split}{tag}.md").write_text(markdown(result))
        print(f"{name}: done in {result['sets'][name]['seconds']} s", flush=True)
    from . import report
    report.write(run)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--sets", default="ami,icsi,smart_turn")
    parser.add_argument("--split", default="test")
    parser.add_argument("--manifest-root", default="training/data/manifests")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()
    result = run_comparison(Path(args.run), args.checkpoint, args.sets, args.split, args.manifest_root,
                            pick_device(args.device), args.workers, args.resamples)
    print(markdown(result))


if __name__ == "__main__":
    main()
