"""Fit decision heads directly on a fixed body, without a training run.

    PYTHONPATH=training:python .venv-train/bin/python -m model.headfit --checkpoint runs/ws-calls-wise/best.pt \
        --manifests training/data/manifests/floor_dense --heads floor_head --out runs/hf-floor

The body (encoder and pooling) turns each clip into one summary of 384 numbers. Summaries are computed once and
kept; a head is then fitted on them in seconds. The body and the other heads are not touched, so every other
skill scores exactly as before: a skill added this way costs the others nothing. What it cannot do is teach the
body to hear something new; that still takes a training run (`model.train`) and a merge (`model.merge`).

`--echo-passes N` adds N passes over the training clips with the other side's voice coming back through the
microphone (a speakerphone), and checks each validation set a second time that way ("<set>+echo").

Writes best.pt (the checkpoint with the fitted heads), report.json (validation before and after, per epoch) and
summaries/ (the cache, keyed by the body's weights).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .augment import AUGMENTS
from .integrity import dataset_key, fingerprint, input_version, sha, SplitGuard, train_files
from .data import PauseDataset
from .echoed import EchoedPauses
from .losses import cuewise_loss
from .network import CuewiseNet, load_checkpoint
from .train import collate, evaluate, parse_manifests, pick_device

OUTPUT_OF = {"classifier": "end_of_turn", "continue_head": "will_continue", "floor_head": "floor", "complete_head": "complete"}
LABELS = ("end_of_turn", "will_continue", "floor", "complete")
Arrays = dict[str, torch.Tensor]


def body_id(model: CuewiseNet) -> str:
    """Names the body's weights: summaries are reused only for the body that made them."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if not name.startswith(tuple(OUTPUT_OF)):
            digest.update(name.encode()); digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()[:12]


@torch.no_grad()
def summarize(model: CuewiseNet, dataset: Dataset, device: torch.device, batch: int = 32, workers: int = 0) -> Arrays:
    """The body's summary of every clip, with the clip's labels."""
    model.eval().to(device)
    parts: dict[str, list] = {key: [] for key in ("pooled", *LABELS)}
    for items in DataLoader(dataset, batch_size=batch, num_workers=workers, collate_fn=collate):
        parts["pooled"].append(model.pooled(items["input_features"].to(device)).float().cpu())
        for key in LABELS:
            parts[key].append(items[key])
    return {key: torch.cat(values) for key, values in parts.items()}


def batches(arrays: Arrays, size: int, order: torch.Tensor | None = None):
    order = torch.arange(len(arrays["pooled"])) if order is None else order
    for i in range(0, len(order), size):
        index = order[i:i + size]
        yield {"input_features": arrays["pooled"][index], **{key: arrays[key][index] for key in LABELS}}


def on_summaries(model: CuewiseNet) -> CuewiseNet:
    """The same model, fed summaries instead of clips: its body is skipped, its heads are the real ones."""
    model.pooled = lambda summary: summary
    return model.to("cpu")


def fitted_score(reports: dict[str, dict], fitted: tuple[str, ...]) -> float:
    """Mean over validation sets of what the fitted heads are judged on: AUROC, and for the floor head the AUROC of
    barge-in against backchannel."""
    values = []
    for report in reports.values():
        for head in fitted:
            value = report.get(OUTPUT_OF[head], {}).get("auroc_barge_in" if head == "floor_head" else "auroc")
            if value is not None:
                values.append(value)
    return float(np.mean(values)) if values else 0.0


def fit(model: CuewiseNet, train: Arrays, vals: dict[str, Arrays], fitted: tuple[str, ...], epochs: int = 30,
        lr: float = 1e-3, weight_decay: float = 1e-2, batch: int = 256, seed: int = 0) -> dict:
    """Fit the named heads of a model made by `on_summaries`. Epoch 0 is the heads as they came, so the result is
    never worse on validation than the start. The model ends with the best epoch's heads."""
    torch.manual_seed(seed)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(fitted)
    weights = {output: float(head in fitted) for head, output in OUTPUT_OF.items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    steps = epochs * max(1, -(-len(train["pooled"]) // batch))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

    def check(epoch: int) -> dict:
        reports = {name: evaluate(model, batches(arrays, 1024), torch.device("cpu")) for name, arrays in vals.items()}
        return {"epoch": epoch, "score": fitted_score(reports, fitted), "val_sets": reports}

    history = [check(0)]
    best, best_state = history[0], {k: v.clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        for head in fitted:
            getattr(model, head).train()  # dropout in the fitted heads only
        for items in batches(train, batch, torch.randperm(len(train["pooled"]))):
            loss, _ = cuewise_loss(model(items["input_features"]), items, weights)
            if loss.requires_grad:  # a batch can hold no label for the fitted heads
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            schedule.step()
        history.append(check(epoch))
        if history[-1]["score"] > best["score"]:
            best, best_state = history[-1], {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {"best_epoch": best["epoch"], "before": history[0], "after": best,
            "scores": [round(h["score"], 4) for h in history]}


def cached(model: CuewiseNet, dataset: PauseDataset, path: Path, device: torch.device, workers: int) -> Arrays:
    key = fingerprint(input_version("headfit", "echo_data", "echoed"), body_id(model), dataset.seed,
                      dataset_key(dataset.records, dataset.data_dir, paired=isinstance(dataset, EchoedPauses)))
    path = path.with_stem(f"{path.stem}-{key}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(summarize(model, dataset, device, workers=workers), path)
        print("summarized", path.name, len(dataset), flush=True)
    return torch.load(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifests", required=True, help='folders with train.jsonl and val.jsonl; "name*2" repeats a set')
    parser.add_argument("--val-extra", default="", help="folders used for validation only")
    parser.add_argument("--heads", default="floor_head", help=f"comma-separated, from {', '.join(OUTPUT_OF)}")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-dir", default="training/data", type=Path)
    parser.add_argument("--augment", choices=sorted(AUGMENTS), default="default")
    parser.add_argument("--augmented-passes", type=int, default=0, help="extra passes over the training clips, augmented")
    parser.add_argument("--echo-passes", type=int, default=0, help="extra passes with the other side's voice as an echo")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    fitted = tuple(args.heads.split(","))
    assert set(fitted) <= set(OUTPUT_OF), f"unknown head in {fitted}"
    device, model = pick_device(args.device), load_checkpoint(args.checkpoint)
    start = {k: v.clone() for k, v in model.state_dict().items()}
    body, manifests = body_id(model), parse_manifests(args.manifests)
    store = lambda path, split, tag="": args.out / "summaries" / f"{path.name}-{split}{tag}-{args.limit or 'all'}-{body}.pt"
    validation = [p for p, _ in manifests]
    if args.val_extra:
        validation.extend(p for p, _ in parse_manifests(args.val_extra))
    guard = SplitGuard(r for path in validation if (path / "val.jsonl").exists()
                       for r in PauseDataset(path / "val.jsonl", args.data_dir, limit=args.limit).records)
    guard.check(train_files(args.manifests))
    guard.checkpoint(args.checkpoint)
    parts, vals = [], {}
    for path, repeat in manifests:
        clips = lambda augment=None, seed=0: PauseDataset(path / "train.jsonl", args.data_dir, augment=augment, limit=args.limit, seed=seed)
        passes = [cached(model, clips(), store(path, "train"), device, args.workers)]
        passes += [cached(model, clips(AUGMENTS[args.augment], n), store(path, "train", f"-{args.augment}{n}"), device, args.workers)
                   for n in range(1, args.augmented_passes + 1)]
        passes += [cached(model, EchoedPauses(path / "train.jsonl", args.data_dir, limit=args.limit, seed=n), store(path, "train", f"-echo{n}"),
                          device, args.workers) for n in range(1, args.echo_passes + 1)]
        parts += passes * repeat
    for path in validation:
        if (path / "val.jsonl").exists():
            vals[path.name] = cached(model, PauseDataset(path / "val.jsonl", args.data_dir, limit=args.limit), store(path, "val"), device, args.workers)
            if args.echo_passes:
                vals[f"{path.name}+echo"] = cached(model, EchoedPauses(path / "val.jsonl", args.data_dir, limit=args.limit),
                                                   store(path, "val", "-echo"), device, args.workers)
    train = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    result = fit(on_summaries(model), train, vals, fitted, epochs=args.epochs, lr=args.lr)
    del model.pooled  # the real body again
    state = model.state_dict()
    assert all(torch.equal(state[k], start[k]) for k in state if not k.startswith(fitted)), "only the fitted heads may change"
    torch.save(state, args.out / "best.pt")
    result.update(checkpoint=str(args.checkpoint), checkpoint_sha256=sha(args.checkpoint), manifests=args.manifests, body=body, fitted=list(fitted), train_examples=len(train["pooled"]))
    (args.out / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"best_epoch": result["best_epoch"], "scores": result["scores"]}))
    for name in vals:
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in result["after"]["val_sets"][name].get("floor", {}).items()},
              {h: round(result["after"]["val_sets"][name][h]["auroc"], 4) for h in ("end_of_turn", "will_continue")
               if result["after"]["val_sets"][name][h].get("auroc") is not None})


if __name__ == "__main__":
    main()
