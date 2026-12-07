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
from .network import CuewiseNet
from .train import collate, datasets, evaluate, pick_device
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
    model = CuewiseNet()
    if args.checkpoint:
        model.load_state_dict(torch.load(run / args.checkpoint, map_location="cpu"))
    elif config.get("warm_start"):
        load_smart_turn(model, Path(config["warm_start"]).expanduser())
    device = pick_device(args.device)
    model.to(device)
    val = datasets([Path(m) for m in config["manifests"].split(",")], Path(config["data_dir"]), "val", None, config.get("limit"))
    started = time.time()
    result = evaluate(model, DataLoader(val, batch_size=config.get("batch", 32), num_workers=args.workers, collate_fn=collate), device)
    out = run / (args.out or ("start.json" if not args.checkpoint else f"{Path(args.checkpoint).stem}-val.json"))
    out.write_text(json.dumps({"model": args.checkpoint or ("warm start" if config.get("warm_start") else "random"),
                               "examples": len(val), "seconds": round(time.time() - started), "val": result}, indent=2))
    print(report.markdown(report.write(run)))


if __name__ == "__main__":
    main()
