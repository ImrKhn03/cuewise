"""Cut a trained model's window and re-seat its heads, without a training run.

    PYTHONPATH=training:python .venv-train/bin/python -m model.reseat --checkpoint runs/hf-final/best.pt --seconds 4 \
        --manifests training/data/manifests/perit_silence,training/data/manifests/open_yap_silence,training/data/manifests/smart_turn \
        --sample 8000 --out runs/v0.8/fast.pt

`model.weightspace.cut_window` makes the body read only the last seconds of the audio, which makes every read that
much cheaper. The heads were fitted to the summaries of the whole window, and the cut body's summaries differ a
little, so each head is fitted again on the cut body's summaries to answer as the whole model answers on the same
clip. No labels are used: what a head means and where its scores sit stay the whole model's, and nothing is tuned
towards one data set. The body is not touched.

Clips are a random sample of each manifest's training rows (the same sample every time). Writes <out> (the cut model)
and <out>.reseat.json (how far each head's answers were from the whole model's, before and after).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import PauseDataset
from .network import CuewiseNet, load_checkpoint, net_for
from .train import collate, parse_manifests, pick_device
from .weightspace import cut_window

HEADS = ("classifier", "continue_head", "floor_head", "complete_head")


def heads_of(model: CuewiseNet) -> dict[str, torch.nn.Module]:
    return {name: getattr(model, name) for name in HEADS if getattr(model, name, None) is not None}


def cut_model(whole: CuewiseNet, seconds: float) -> CuewiseNet:
    """The same weights reading only the last `seconds`; its heads start as the whole model's."""
    state = cut_window(whole.state_dict(), seconds)
    model = net_for(state)
    model.load_state_dict(state)
    return model


@torch.no_grad()
def gaps(whole: CuewiseNet, cut: CuewiseNet, whole_summaries: torch.Tensor, cut_summaries: torch.Tensor) -> dict[str, float]:
    """Per head, the root-mean-square difference between the cut model's logits and the whole model's."""
    ours, theirs = heads_of(cut), heads_of(whole)
    return {name: float((ours[name].eval()(cut_summaries) - theirs[name].eval()(whole_summaries)).pow(2).mean().sqrt()) for name in ours}


def fit_heads(whole: CuewiseNet, cut: CuewiseNet, whole_summaries: torch.Tensor, cut_summaries: torch.Tensor, epochs: int = 8,
              lr: float = 3e-4, weight_decay: float = 1e-2, batch: int = 256, seed: int = 0) -> dict[str, dict[str, float]]:
    """Fit the cut model's heads, in place, to the whole model's logits on the same clips. `whole_summaries` and
    `cut_summaries` are the two bodies' summaries of those clips, row for row. Returns each head's gap before and after."""
    if len(whole_summaries) != len(cut_summaries) or len(cut_summaries) == 0:
        raise ValueError("the two bodies' summaries must cover the same clips, and at least one")
    torch.manual_seed(seed)
    before = gaps(whole, cut, whole_summaries, cut_summaries)
    with torch.no_grad():
        targets = {name: module.eval()(whole_summaries) for name, module in heads_of(whole).items()}
    for name, module in heads_of(cut).items():
        optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=weight_decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * -(-len(cut_summaries) // batch))
        for _ in range(epochs):
            module.train()
            for index in torch.randperm(len(cut_summaries)).split(batch):
                loss = torch.nn.functional.mse_loss(module(cut_summaries[index]), targets[name][index])
                optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
        module.eval()
    after = gaps(whole, cut, whole_summaries, cut_summaries)
    return {name: {"before": before[name], "after": after[name]} for name in before}


@torch.no_grad()
def summaries(whole: CuewiseNet, cut: CuewiseNet, clips, device: torch.device, batch: int = 64, workers: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Both bodies' summaries of the same clips: the features are computed once and read by each body."""
    whole.eval().to(device); cut.eval().to(device)
    a, b = [], []
    for items in DataLoader(clips, batch_size=batch, num_workers=workers, collate_fn=collate):
        features = items["input_features"].to(device)
        a.append(whole.pooled(features).float().cpu()); b.append(cut.pooled(features).float().cpu())
    whole.to("cpu"); cut.to("cpu")
    return torch.cat(a), torch.cat(b)


def sample(dataset, count: int | None, seed: int = 20261213):
    """A random `count` of a set's rows, the same every time; the whole set when it has no more than that."""
    if count is None or len(dataset) <= count:
        return dataset
    return Subset(dataset, np.sort(np.random.default_rng(seed).permutation(len(dataset))[:count]).tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path, help="the whole model")
    parser.add_argument("--seconds", required=True, type=float, help="the window of the cut model")
    parser.add_argument("--manifests", required=True, help="folders with train.jsonl whose clips the heads are fitted on")
    parser.add_argument("--sample", type=int, default=8000, help="clips taken from each manifest")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-dir", default="training/data", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    device, whole = pick_device(args.device), load_checkpoint(args.checkpoint)
    cut = cut_model(whole, args.seconds)
    parts, counts = [], {}
    for path, _ in parse_manifests(args.manifests):
        clips = sample(PauseDataset(path / "train.jsonl", args.data_dir), args.sample)
        parts.append(summaries(whole, cut, clips, device, workers=args.workers))
        counts[path.name] = len(clips)
        print("summarized", path.name, len(clips), flush=True)
    report = fit_heads(whole, cut, torch.cat([a for a, _ in parts]), torch.cat([b for _, b in parts]), epochs=args.epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cut.state_dict(), args.out)
    result = {"checkpoint": str(args.checkpoint), "manifests": args.manifests, "window_seconds": args.seconds, "clips": counts, "logit_gap_to_whole_model": report}
    args.out.with_name(args.out.name + ".reseat.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
