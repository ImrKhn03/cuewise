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


def parse_manifests(spec: str) -> list[tuple[Path, int]]:
    """"ami,icsi,smart_turn*3" -> [(ami, 1), (icsi, 1), (smart_turn, 3)]: a repeat count weights a smaller set."""
    out = []
    for part in spec.split(","):
        path, _, repeat = part.partition("*")
        out.append((Path(path), int(repeat or 1)))
    return out


def datasets(manifests: list[tuple[Path, int]], data_dir: Path, split: str, augment, limit: int | None,
             complete_corpora: tuple[str, ...] = ()) -> ConcatDataset:
    parts = []
    for path, repeat in manifests:
        ds = PauseDataset(path / f"{split}.jsonl", data_dir, augment=augment, limit=limit, complete_corpora=complete_corpora)
        parts += [ds] * repeat
    return ConcatDataset(parts)


def val_sets(manifests: list[tuple[Path, int]], data_dir: Path, limit: int | None,
             complete_corpora: tuple[str, ...] = ()) -> dict[str, PauseDataset]:
    """One validation set per manifest that has one (ICSI has none by design)."""
    sets = {path.name: PauseDataset(path / "val.jsonl", data_dir, limit=limit, complete_corpora=complete_corpora) for path, _ in manifests
            if (path / "val.jsonl").exists()}
    return {name: ds for name, ds in sets.items() if len(ds)}


@torch.no_grad()
def evaluate(model: CuewiseNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    binary = ("end_of_turn", "will_continue") + (("complete",) if getattr(model, "complete_head", None) is not None else ())
    collected = {head: ([], []) for head in (*binary, "floor")}
    for batch in loader:
        outputs = model(batch["input_features"].to(device))
        for head in binary:
            collected[head][0].append(torch.sigmoid(outputs[head]).float().cpu().numpy())
            collected[head][1].append(batch[head].numpy())
        collected["floor"][0].append(torch.softmax(outputs["floor"], -1).float().cpu().numpy())
        collected["floor"][1].append(batch["floor"].numpy())
    report = {head: binary_report(np.concatenate(collected[head][0]), np.concatenate(collected[head][1]))
              for head in binary}
    probabilities, labels = np.concatenate(collected["floor"][0]), np.concatenate(collected["floor"][1])
    labelled = labels != IGNORE
    if labelled.any():
        predicted = probabilities[labelled].argmax(-1)
        truth = labels[labelled]
        report["floor"] = {"n": int(labelled.sum()), "accuracy": float((predicted == truth).mean()),
                           **{f"recall_{name}": float((predicted[truth == i] == i).mean()) if (truth == i).any() else None
                              for i, name in enumerate(FLOOR_CLASSES)}}
    return report


def validate(model: CuewiseNet, loaders: dict[str, DataLoader], device: torch.device) -> dict:
    """Per-set reports. "val" is the first set's (kept for older tools); the run score is the mean of set scores,
    so a checkpoint must do well on every set, not only the biggest."""
    reports = {name: evaluate(model, loader, device) for name, loader in loaders.items()}
    return {"val": next(iter(reports.values())), "val_sets": reports,
            "score": float(np.mean([score(r) for r in reports.values()]))}


def score(report: dict) -> float:
    values = [report[h]["auroc"] for h in ("end_of_turn", "will_continue", "complete") if report.get(h, {}).get("auroc") is not None]
    return float(np.mean(values)) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", required=True, help="comma-separated directories with train.jsonl and val.jsonl; dir*N repeats a set N times")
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
    parser.add_argument("--complete-from", default="",
                        help="corpora whose end-of-turn label means 'sentence complete' (e.g. smart_turn): adds the "
                             "complete head, warm-started from Smart Turn's classifier, and trains it on them")
    parser.add_argument("--compare-test", default="ami,icsi,smart_turn",
                        help="test sets for the end-of-run comparison with Smart Turn ('' to skip)")
    parser.add_argument("--manifest-root", default="training/data/manifests")
    parser.add_argument("--no-start-eval", action="store_true", help="skip validating the starting point (epoch 0)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    manifests = parse_manifests(args.manifests)
    device = pick_device(args.device)
    complete_from = tuple(c for c in args.complete_from.split(",") if c)
    train = datasets(manifests, Path(args.data_dir), "train", default_augment, args.limit, complete_from)
    vals = val_sets(manifests, Path(args.data_dir), args.limit, complete_from)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate,
                        persistent_workers=args.workers > 0, drop_last=len(train) > args.batch)
    val_loaders = {name: DataLoader(ds, batch_size=args.batch, num_workers=args.workers, collate_fn=collate) for name, ds in vals.items()}

    model = CuewiseNet(complete_head=bool(complete_from))
    warm = load_smart_turn(model, Path(args.warm_start).expanduser()) if args.warm_start else None
    model.to(device)
    base = [p for n, p in model.named_parameters() if not n.startswith(NEW_HEADS)]
    heads = [p for n, p in model.named_parameters() if n.startswith(NEW_HEADS)]
    optimizer = torch.optim.AdamW([{"params": base, "lr": args.lr}, {"params": heads, "lr": args.head_lr}], weight_decay=0.01)
    steps = max(1, args.epochs * len(loader))
    warmup = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

    config = {**vars(args), "device": str(device), "train_examples": len(train), "val_examples": sum(map(len, vals.values())),
              "val_sets": {name: len(ds) for name, ds in vals.items()},
              "warm_start_loaded": len(warm.loaded) if warm else 0, "floor_classes": FLOOR_CLASSES}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log = open(out / "metrics.jsonl", "a")
    best, step, started = -1.0, 0, time.time()
    if not args.no_start_eval:
        start = validate(model, val_loaders, device)
        log.write(json.dumps({"epoch": 0, "step": 0, **start}) + "\n"); log.flush()
        print(json.dumps({"epoch": 0, **start}), flush=True)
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
        torch.save(model.state_dict(), out / "last.pt")  # before validating: a validation failure never loses the epoch
        torch.save(model.state_dict(), out / f"epoch-{epoch}.pt")
        result = validate(model, val_loaders, device)
        log.write(json.dumps({"epoch": epoch, "step": step, **result}) + "\n"); log.flush()
        if result["score"] > best:
            best = result["score"]
            torch.save(model.state_dict(), out / "best.pt")
        print(json.dumps({"epoch": epoch, **result}), flush=True)
    log.close()
    if args.compare_test and args.warm_start:
        from .compare import run_comparison
        run_comparison(out, "best.pt", args.compare_test, "test", args.manifest_root, device, args.workers)
    print(run_report.markdown(run_report.write(out)), flush=True)


if __name__ == "__main__":
    main()
