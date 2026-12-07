"""Train Cuewise v0 from the M1 manifests, warm-started from Smart Turn v3.2.

    PYTHONPATH=training:python .venv-train/bin/python -m model.train \
        --manifests training/data/manifests/ami,training/data/manifests/icsi --data-dir training/data \
        --warm-start ~/.cache/cuewise/smart-turn-v3.2-gpu.onnx --out runs/v0

Each manifest directory holds train.jsonl and val.jsonl. Writes best.pt / last.pt (state dicts),
metrics.jsonl (training and validation numbers; epoch 0 is the starting point before training), config.json,
and report.md / report.json (see `model.report`) to --out.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from . import report as run_report
from .augment import default_augment
from .data import IGNORE, PauseDataset
from .losses import cuewise_loss
from .metrics import binary_report
from .network import FLOOR_CLASSES, CuewiseNet
from .warm_start import load_smart_turn

NEW_HEADS = ("continue_head", "floor_head")


def pick_device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def collate(items: list[dict]) -> dict:
    return {key: [item[key] for item in items] if key == "id" else torch.stack([item[key] for item in items])
            for key in items[0]}


def datasets(manifests: list[Path], data_dir: Path, split: str, augment, limit: int | None) -> ConcatDataset:
    return ConcatDataset([PauseDataset(m / f"{split}.jsonl", data_dir, augment=augment, limit=limit) for m in manifests])


@torch.no_grad()
def evaluate(model: CuewiseNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    collected = {"end_of_turn": ([], []), "will_continue": ([], []), "floor": ([], [])}
    for batch in loader:
        outputs = model(batch["input_features"].to(device))
        for head in ("end_of_turn", "will_continue"):
            collected[head][0].append(torch.sigmoid(outputs[head]).float().cpu().numpy())
            collected[head][1].append(batch[head].numpy())
        collected["floor"][0].append(torch.softmax(outputs["floor"], -1).float().cpu().numpy())
        collected["floor"][1].append(batch["floor"].numpy())
    report = {head: binary_report(np.concatenate(collected[head][0]), np.concatenate(collected[head][1]))
              for head in ("end_of_turn", "will_continue")}
    probabilities, labels = np.concatenate(collected["floor"][0]), np.concatenate(collected["floor"][1])
    labelled = labels != IGNORE
    if labelled.any():
        predicted = probabilities[labelled].argmax(-1)
        truth = labels[labelled]
        report["floor"] = {"n": int(labelled.sum()), "accuracy": float((predicted == truth).mean()),
                           **{f"recall_{name}": float((predicted[truth == i] == i).mean()) if (truth == i).any() else None
                              for i, name in enumerate(FLOOR_CLASSES)}}
    return report


def score(report: dict) -> float:
    values = [report[h]["auroc"] for h in ("end_of_turn", "will_continue") if report.get(h, {}).get("auroc") is not None]
    return float(np.mean(values)) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", required=True, help="comma-separated directories with train.jsonl and val.jsonl")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--warm-start", default=None, help="Smart Turn v3.2 fp32 ONNX")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5, help="encoder, pooling and end-of-turn head")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="new heads")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="examples per manifest (smoke runs)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--no-start-eval", action="store_true", help="skip validating the starting point (epoch 0)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    manifests = [Path(m) for m in args.manifests.split(",")]
    device = pick_device(args.device)
    train = datasets(manifests, Path(args.data_dir), "train", default_augment, args.limit)
    val = datasets(manifests, Path(args.data_dir), "val", None, args.limit)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate,
                        persistent_workers=args.workers > 0, drop_last=len(train) > args.batch)
    val_loader = DataLoader(val, batch_size=args.batch, num_workers=args.workers, collate_fn=collate)

    model = CuewiseNet()
    warm = load_smart_turn(model, Path(args.warm_start).expanduser()) if args.warm_start else None
    model.to(device)
    base = [p for n, p in model.named_parameters() if not n.startswith(NEW_HEADS)]
    heads = [p for n, p in model.named_parameters() if n.startswith(NEW_HEADS)]
    optimizer = torch.optim.AdamW([{"params": base, "lr": args.lr}, {"params": heads, "lr": args.head_lr}], weight_decay=0.01)
    steps = max(1, args.epochs * len(loader))
    warmup = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

    config = {**vars(args), "device": str(device), "train_examples": len(train), "val_examples": len(val),
              "warm_start_loaded": len(warm.loaded) if warm else 0, "floor_classes": FLOOR_CLASSES}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log = open(out / "metrics.jsonl", "a")
    best, step, started = -1.0, 0, time.time()
    if not args.no_start_eval:
        start = evaluate(model, val_loader, device)
        log.write(json.dumps({"epoch": 0, "step": 0, "val": start}) + "\n"); log.flush()
        print(json.dumps({"epoch": 0, "score": round(score(start), 4), "val": start}), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loader:
            outputs = model(batch["input_features"].to(device))
            loss, parts = cuewise_loss(outputs, {k: v.to(device) for k, v in batch.items() if k != "id"})
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); step += 1
            if step % 50 == 0 or step == 1:
                log.write(json.dumps({"step": step, "epoch": epoch, "loss": float(loss.detach()), **parts,
                                      "elapsed_s": round(time.time() - started)}) + "\n"); log.flush()
        report = evaluate(model, val_loader, device)
        log.write(json.dumps({"epoch": epoch, "step": step, "val": report}) + "\n"); log.flush()
        torch.save(model.state_dict(), out / "last.pt")
        if score(report) > best:
            best = score(report)
            torch.save(model.state_dict(), out / "best.pt")
        print(json.dumps({"epoch": epoch, "score": round(score(report), 4), "val": report}), flush=True)
    log.close()
    print(run_report.markdown(run_report.write(out)), flush=True)


if __name__ == "__main__":
    main()
