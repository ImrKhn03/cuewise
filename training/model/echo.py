"""The echo skill: is the sound in the caller's microphone only the agent's own voice coming back?

A small network beside the turn model. It hears the last 3 s of the caller's microphone and of what the agent
said (the model's own features of both) and answers with one probability, `echo`. While the agent speaks, a
voice agent reads it together with the interruption head: a "barge-in" that is only an echo is ignored.

    PYTHONPATH=training:python .venv-train/bin/python -m model.echo --out runs/echo-v1 --epochs 6

What it is judged on is what the agent would do with it. An echo taken for the caller stops the agent for
nothing; a caller taken for an echo is worse, the agent talks over a real interruption. So the cut-off is set where
at most 1% of the clips in which the caller really speaks over the agent are called an echo, and the score is the
share of echoes caught at that cut-off.

Writes <out>/best.pt (the network's weights), metrics.jsonl, config.json and report.md.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .echo_data import HEARD, KINDS, EchoDataset
from .metrics import auroc
from .network import N_MELS

LAGS = 40        # frames: the agent's voice comes back up to 0.4 s late
NOW = 100        # frames: the answer is about the last second
MISSED = 0.01    # the share of real interruptions that may be called an echo


def lagged(caller: torch.Tensor, agent: torch.Tensor) -> torch.Tensor:
    """[batch, LAGS + 1, frames]: for each delay, how alike the caller's and the agent's spectra are in each frame.
    An echo is the agent's own spectrum a little later, so it draws a ridge at its delay."""
    def scaled(x: torch.Tensor) -> torch.Tensor:  # each band against its own level over the clip
        return (x - x.mean(dim=2, keepdim=True)) / (x.std(dim=2, keepdim=True) + 1e-3)
    c, a = scaled(caller), scaled(agent)
    rows = [(c * a).mean(dim=1)]
    rows += [F.pad((c[:, :, lag:] * a[:, :, :-lag]).mean(dim=1), (lag, 0)) for lag in range(1, LAGS + 1)]
    return torch.stack(rows, dim=1)


def likeness(caller: torch.Tensor, agent: torch.Tensor) -> torch.Tensor:
    """The yardstick without learning: the best likeness over the delays, in the last second."""
    return lagged(caller, agent)[:, :, -NOW:].mean(dim=2).max(dim=1).values


class EchoNet(nn.Module):
    def __init__(self, width: int = 96, dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.inp = nn.Conv1d(2 * N_MELS + LAGS + 1, width, 5, padding=2)
        self.norms = nn.ModuleList([nn.GroupNorm(1, width) for _ in dilations])
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GELU(), nn.Conv1d(width, width, 1))
                                     for d in dilations])
        self.out = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, caller: torch.Tensor, agent: torch.Tensor) -> torch.Tensor:
        """caller, agent: [batch, 80, HEARD] features of the microphone and of what the agent said. One logit each."""
        x = self.inp(torch.cat([caller, agent, lagged(caller, agent)], dim=1))
        for norm, block in zip(self.norms, self.blocks):
            x = x + block(norm(x))
        return self.out(x[:, :, -NOW:].mean(dim=2)).squeeze(-1)


def judge(scores: np.ndarray, labels: np.ndarray, kinds: np.ndarray, over_db: np.ndarray) -> dict:
    """How an agent would fare with these scores. The cut-off lets MISSED of the double-talk clips through as echo."""
    echo, talk, alone = labels >= 0.5, kinds == KINDS.index("double_talk"), kinds == KINDS.index("caller_alone")
    quiet = (kinds == KINDS.index("agent_alone")) & ~echo
    cut = float(np.quantile(scores[talk], 1 - MISSED)) if talk.any() else 0.5
    def share(mask: np.ndarray, at: float) -> float | None:
        return float((scores[mask] >= at).mean()) if mask.any() else None
    bands = {f"{low}-{high} dB": share(echo & (over_db >= low) & (over_db < high), cut) for low, high in ((5, 15), (15, 25), (25, 41))}
    return {"n": int(len(scores)), "echoes": int(echo.sum()), "auroc": auroc(scores, echo), "cutoff": cut, "caught": share(echo, cut),
            "caught_by_loudness": bands, "caller_alone_called_echo": share(alone, cut), "silence_called_echo": share(quiet, cut),
            "at_half": {"caught": share(echo, 0.5), "interruptions_called_echo": share(talk, 0.5)},
            "score": share(echo, cut) or 0.0}


@torch.no_grad()
def evaluate(model: nn.Module | None, loader: DataLoader, device: torch.device) -> dict:
    """The network's report, or with model=None the report of the yardstick without learning (`likeness`)."""
    if model is not None:
        model.eval()
    scores, labels, kinds, over = [], [], [], []
    for batch in loader:
        caller, agent = batch["caller"].to(device), batch["agent"].to(device)
        scores.append((torch.sigmoid(model(caller, agent)) if model is not None else likeness(caller, agent)).float().cpu())
        labels.append(batch["label"]); kinds.append(batch["kind"]); over.append(batch["over_db"])
    return judge(*(torch.cat(part).numpy() for part in (scores, labels, kinds, over)))


def stack(items: list[dict]) -> dict:
    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


def markdown(config: dict, history: list[dict], yardstick: dict) -> str:
    best = max(history, key=lambda h: h["score"])
    def pct(value) -> str:
        return "–" if value is None else f"{value:.1%}"
    lines = ["# Echo skill", "",
             f"- Fitted on {config['train_clips']:,} moments from two-person calls with a made echo; checked on {best['n']:,} moments from other "
             f"speakers ({best['echoes']:,} echoes). {config['parameters']:,} weights; best epoch {best['epoch']} of {len(history)}.",
             f"- Cut-off: at most {MISSED:.0%} of the clips where the caller really speaks over the agent are called an echo.", "",
             "| | Echoes caught | Quiet echo (5-15 dB over the room) | Medium (15-25 dB) | Loud (25-40 dB) | Caller alone called echo | Silence called echo | AUROC |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in (("Likeness of the two spectra (no learning)", yardstick), ("Echo network", best)):
        bands = r["caught_by_loudness"]
        lines.append(f"| {name} | {pct(r['caught'])} | {pct(bands['5-15 dB'])} | {pct(bands['15-25 dB'])} | {pct(bands['25-41 dB'])} | "
                     f"{pct(r['caller_alone_called_echo'])} | {pct(r['silence_called_echo'])} | {r['auroc']:.3f} |")
    lines += ["", f"At a cut-off of 0.5 the network catches {pct(best['at_half']['caught'])} of the echoes and calls "
              f"{pct(best['at_half']['interruptions_called_echo'])} of the real interruptions an echo.", "",
              "The echoes are made (a delay, a small loudspeaker, a room); recorded speakerphone echo has not been tested.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", default="training/data/manifests/echo")
    parser.add_argument("--data-dir", default="training/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="clips per split (smoke runs)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out, device = Path(args.out), torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    train = EchoDataset(Path(args.manifest) / "train.jsonl", args.data_dir, train=True, seed=args.seed, limit=args.limit)
    val = EchoDataset(Path(args.manifest) / "val.jsonl", args.data_dir, train=False, seed=args.seed, limit=args.limit)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=stack,
                        persistent_workers=args.workers > 0, drop_last=len(train) > args.batch)
    val_loader = DataLoader(val, batch_size=args.batch, num_workers=args.workers, collate_fn=stack)
    model = EchoNet().to(device)
    config = {**vars(args), "train_clips": len(train), "val_clips": len(val), "heard_frames": HEARD,
              "parameters": sum(p.numel() for p in model.parameters())}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = max(1, args.epochs * len(loader))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    yardstick = evaluate(None, val_loader, device)
    log, history, best, step, started = open(out / "metrics.jsonl", "a"), [], -1.0, 0, time.time()
    log.write(json.dumps({"epoch": 0, "yardstick": yardstick}) + "\n"); log.flush()
    print(json.dumps({"yardstick": yardstick}), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loader:
            loss = F.binary_cross_entropy_with_logits(model(batch["caller"].to(device), batch["agent"].to(device)), batch["label"].to(device))
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); schedule.step(); step += 1
            if step % 50 == 0 or step == 1:
                log.write(json.dumps({"step": step, "epoch": epoch, "loss": float(loss.detach()), "elapsed_s": round(time.time() - started)}) + "\n"); log.flush()
        result = {"epoch": epoch, **evaluate(model, val_loader, device)}
        history.append(result)
        log.write(json.dumps(result) + "\n"); log.flush()
        print(json.dumps(result), flush=True)
        if result["score"] > best:
            best = result["score"]
            torch.save(model.state_dict(), out / "best.pt")
        (out / "report.md").write_text(markdown(config, history, yardstick))
    log.close()
    print(markdown(config, history, yardstick), flush=True)


if __name__ == "__main__":
    main()
