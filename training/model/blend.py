"""Weight-space blends of a trained checkpoint with its Smart Turn v3.2 starting point (WiSE-FT).

    PYTHONPATH=training:python .venv-train/bin/python -m model.blend --run runs/v2-ami-icsi-st --checkpoint best.pt

For each alpha, every weight is (1 - alpha) * Smart Turn + alpha * trained. Heads Smart Turn does not have
(will_continue, floor) start random, so they always come from the trained checkpoint. Alpha is chosen on the
run's validation sets with the run's own score (mean over sets); only the chosen blend is then compared with
Smart Turn on the test splits, so the test sets never pick the alpha.

Writes <run>/blend.json, <run>/blend-best.pt and <run>/compare-test-blend.{json,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .compare import run_comparison
from .network import CuewiseNet, net_for
from .integrity import SplitGuard
from .weightspace import require_compatible
from .train import NEW_HEADS, collate, parse_manifests, pick_device, val_sets, validate
from .warm_start import load_smart_turn


def blend(start: dict[str, torch.Tensor], trained: dict[str, torch.Tensor], alpha: float) -> dict[str, torch.Tensor]:
    return {k: v if k.startswith(NEW_HEADS) or not torch.is_floating_point(v) else (1 - alpha) * start[k] + alpha * v
            for k, v in trained.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--alphas", default="0.2,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--test-sets", default="ami,icsi,smart_turn")
    parser.add_argument("--manifest-root", default="training/data/manifests")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    run = Path(args.run)
    config = json.loads((run / "config.json").read_text())
    device = pick_device(args.device)
    trained = torch.load(run / args.checkpoint, map_location="cpu")
    with_complete = any(k.startswith("complete_head.") for k in trained)
    if (run / "start.pt").is_file():
        start = torch.load(run / "start.pt", map_location="cpu")
    else:
        start_model = CuewiseNet(complete_head=with_complete)
        load_smart_turn(start_model, Path(config["warm_start"]).expanduser())
        start = start_model.state_dict()
    require_compatible(start, trained)
    complete_from = tuple(c for c in config.get("complete_from", "").split(",") if c)
    sets = val_sets(parse_manifests(config["manifests"]), Path(config["data_dir"]), config.get("limit"), complete_from)
    SplitGuard(r for ds in sets.values() for r in ds.records).checkpoint(run / args.checkpoint)
    loaders = {n: DataLoader(ds, batch_size=config.get("batch", 32), num_workers=args.workers, collate_fn=collate) for n, ds in sets.items()}
    results = {}
    for alpha in (float(a) for a in args.alphas.split(",")):
        model = net_for(start); model.load_state_dict(blend(start, trained, alpha)); model.to(device)
        results[alpha] = validate(model, loaders, device)
        print(json.dumps({"alpha": alpha, "score": round(results[alpha]["score"], 4)}), flush=True)
    best = max(results, key=lambda a: results[a]["score"])
    torch.save(blend(start, trained, best), run / "blend-best.pt")
    (run / "blend.json").write_text(json.dumps({"checkpoint": args.checkpoint, "best_alpha": best,
                                                "validation": {str(a): r for a, r in results.items()}}, indent=2))
    print(json.dumps({"best_alpha": best}), flush=True)
    if args.test_sets and config.get("warm_start"):
        run_comparison(run, "blend-best.pt", args.test_sets, "test", args.manifest_root, device, args.workers, tag="-blend")


if __name__ == "__main__":
    main()
