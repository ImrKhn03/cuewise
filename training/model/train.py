"""Train Cuewise v0 from the M1 manifests, warm-started from Smart Turn v3.2.

    PYTHONPATH=training:python .venv-train/bin/python -m model.train \
        --manifests training/data/manifests/ami,training/data/manifests/icsi --data-dir training/data \
        --warm-start ~/.cache/cuewise/smart-turn-v3.2-gpu.onnx --out runs/v0

Each manifest directory holds train.jsonl and val.jsonl. Writes start.pt (the exact weights the run started from:
the shared base when runs are later combined by `model.merge`), best.pt / last.pt (state dicts),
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
from .augment import AUGMENTS
from .data import IGNORE, PauseDataset
from .losses import cuewise_loss
from .metrics import auroc, binary_report
from .network import FLOOR_CLASSES, CuewiseNet, net_for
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
        two = truth < 2  # backchannel or barge-in: how well does the head rank the barge-ins above the backchannels?
        stop = probabilities[labelled][two, 1] / (probabilities[labelled][two, :2].sum(-1) + 1e-9)
        report["floor"] = {"n": int(labelled.sum()), "accuracy": float((predicted == truth).mean()),
                           "auroc_barge_in": auroc(stop, truth[two] == 1),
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
    """Mean AUROC of the turn heads the set has labels for. A set with overlap events only has no turn labels: it
    is scored on how well the floor head tells a barge-in from a backchannel."""
    values = [report[h]["auroc"] for h in ("end_of_turn", "will_continue", "complete") if report.get(h, {}).get("auroc") is not None]
    if not values and report.get("floor", {}).get("auroc_barge_in") is not None:
        values = [report["floor"]["auroc_barge_in"]]
    return float(np.mean(values)) if values else 0.0


def starting_model(init: str | None, warm_start: str | None, complete_head: bool):
    """The model a run starts from and the warm-start report (None unless it starts from Smart Turn's weights).
    `init` is a build we already made: every weight comes from it, the heads too."""
    if init and warm_start:
        raise ValueError("--init and --warm-start both name a starting point; give one")
    if init:
        state = torch.load(Path(init).expanduser(), map_location="cpu")
        model = net_for(state)   # the build's own shape: its body size, its window, its heads
        if complete_head and model.complete_head is None:
            raise RuntimeError(f"{init} has no complete head, which --complete-from needs")
        model.load_state_dict(state)
        return model, None
    model = CuewiseNet(complete_head=complete_head)
    return model, (load_smart_turn(model, Path(warm_start).expanduser()) if warm_start else None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", required=True, help="comma-separated directories with train.jsonl and val.jsonl; dir*N repeats a set N times")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--warm-start", default=None, help="Smart Turn v3.2 fp32 ONNX")
    parser.add_argument("--init", default=None, help="start from a build we already made (a saved state dict) instead of --warm-start")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5, help="encoder, pooling and end-of-turn head")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="new heads")
    parser.add_argument("--fresh", default="", help="more parts that start untrained and learn at --head-lr, "
                        "comma-separated (a new body's pool_attention and classifier)")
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
    parser.add_argument("--augment", default="default", choices=sorted(AUGMENTS),
                        help="training augmentation; 'phone' plays every clip through a random phone line")
    parser.add_argument("--val-extra", default="", help="more manifest directories, used for validation only")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    manifests = parse_manifests(args.manifests)
    device = pick_device(args.device)
    complete_from = tuple(c for c in args.complete_from.split(",") if c)
    train = datasets(manifests, Path(args.data_dir), "train", AUGMENTS[args.augment], args.limit, complete_from)
    extra = parse_manifests(args.val_extra) if args.val_extra else []
    vals = val_sets(manifests + extra, Path(args.data_dir), args.limit, complete_from)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate,
                        persistent_workers=args.workers > 0, drop_last=len(train) > args.batch)
    val_loaders = {name: DataLoader(ds, batch_size=args.batch, num_workers=args.workers, collate_fn=collate) for name, ds in vals.items()}

    model, warm = starting_model(args.init, args.warm_start, bool(complete_from))
    torch.save(model.state_dict(), out / "start.pt")  # new heads included: runs with one seed share this start exactly
    model.to(device)
    fresh = NEW_HEADS + tuple(part for part in args.fresh.split(",") if part)
    base = [p for n, p in model.named_parameters() if not n.startswith(fresh)]
    heads = [p for n, p in model.named_parameters() if n.startswith(fresh)]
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
