"""Evaluate a model on a run's validation set without training it.

    PYTHONPATH=training:python .venv-train/bin/python -m model.evaluate --run runs/v0-ami            # starting point
    PYTHONPATH=training:python .venv-train/bin/python -m model.evaluate --run runs/v0-ami --checkpoint best.pt --out best-val.json

Uses the run's own config.json (manifests, data directory, warm start), so the numbers are on exactly the
examples the run validated on. With no --checkpoint it evaluates the starting point (the warm start, or random
weights) and writes <run>/start.json, which `model.report` uses as epoch 0. Then rewrites the run's report.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import report
from .network import CuewiseNet, load_checkpoint
from .train import collate, parse_manifests, pick_device, val_sets, validate
from .warm_start import load_smart_turn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default=None, help="state dict inside the run (default: the starting point)")
    parser.add_argument("--out", default=None, help="output file inside the run (default: start.json)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    run = Path(args.run)
    config = json.loads((run / "config.json").read_text())
    torch.manual_seed(config.get("seed", 0))  # same random new heads as the run started with
    complete_from = tuple(c for c in config.get("complete_from", "").split(",") if c)
    model = CuewiseNet(complete_head=bool(complete_from))
    if args.checkpoint:
        model = load_checkpoint(run / args.checkpoint)
    elif (run / "start.pt").is_file():
        model = load_checkpoint(run / "start.pt")
    elif config.get("init"):
        model = load_checkpoint(Path(config["init"]).expanduser())
    elif config.get("warm_start"):
        load_smart_turn(model, Path(config["warm_start"]).expanduser())
    device = pick_device(args.device)
    model.to(device)
    sets = val_sets(parse_manifests(config["manifests"]), Path(config["data_dir"]), config.get("limit"), complete_from)
    loaders = {name: DataLoader(ds, batch_size=config.get("batch", 32), num_workers=args.workers, collate_fn=collate) for name, ds in sets.items()}
    started = time.time()
    result = validate(model, loaders, device)
    out = run / (args.out or ("start.json" if not args.checkpoint else f"{Path(args.checkpoint).stem}-val.json"))
    out.write_text(json.dumps({"model": args.checkpoint or ("start.pt" if (run / "start.pt").exists() else config.get("init") or config.get("warm_start") or "random"),
                               "examples": sum(map(len, sets.values())), "seconds": round(time.time() - started), **result}, indent=2))
    print(report.markdown(report.write(run)))


if __name__ == "__main__":
    main()
