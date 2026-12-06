"""Temperature scaling: one temperature per head, fitted on validation data so probabilities mean what they say.

    PYTHONPATH=training:python .venv-train/bin/python -m model.calibrate --checkpoint runs/v0/best.pt \
        --manifests ... --data-dir training/data --out runs/v0/calibration.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import IGNORE
from .metrics import expected_calibration_error
from .network import CuewiseNet
from .train import collate, datasets, pick_device

GRID = np.exp(np.linspace(np.log(0.25), np.log(4.0), 241))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def fit_binary(logits: np.ndarray, labels: np.ndarray) -> float:
    keep = ~np.isnan(labels)
    z, y = logits[keep], labels[keep]
    if len(y) == 0:
        return 1.0
    def nll(t):
        p = np.clip(_sigmoid(z / t), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(min(GRID, key=nll))


def fit_multiclass(logits: np.ndarray, labels: np.ndarray) -> float:
    keep = labels != IGNORE
    z, y = logits[keep], labels[keep].astype(int)
    if len(y) == 0:
        return 1.0
    def nll(t):
        scaled = z / t - (z / t).max(-1, keepdims=True)
        log_p = scaled - np.log(np.exp(scaled).sum(-1, keepdims=True))
        return -np.mean(log_p[np.arange(len(y)), y])
    return float(min(GRID, key=nll))


@torch.no_grad()
def collect(model: CuewiseNet, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    out = {k: [] for k in ("end_of_turn", "will_continue", "floor", "y_end_of_turn", "y_will_continue", "y_floor")}
    for batch in loader:
        o = model(batch["input_features"].to(device))
        for head in ("end_of_turn", "will_continue", "floor"):
            out[head].append(o[head].float().cpu().numpy())
            out[f"y_{head}"].append(batch[head].numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifests", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = pick_device(args.device)
    model = CuewiseNet()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.to(device)
    val = datasets([Path(m) for m in args.manifests.split(",")], Path(args.data_dir), "val", None, args.limit)
    data = collect(model, DataLoader(val, batch_size=args.batch, collate_fn=collate), device)
    temperatures = {head: fit_binary(data[head], data[f"y_{head}"]) for head in ("end_of_turn", "will_continue")}
    temperatures["floor"] = fit_multiclass(data["floor"], data["y_floor"])
    report = {}
    for head in ("end_of_turn", "will_continue"):
        keep = ~np.isnan(data[f"y_{head}"])
        y = data[f"y_{head}"][keep]
        report[head] = {"temperature": temperatures[head],
                        "ece_before": expected_calibration_error(_sigmoid(data[head][keep]), y),
                        "ece_after": expected_calibration_error(_sigmoid(data[head][keep] / temperatures[head]), y)}
    report["floor"] = {"temperature": temperatures["floor"]}
    Path(args.out).write_text(json.dumps({"temperatures": temperatures, "report": report}, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
