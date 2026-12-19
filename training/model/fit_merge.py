"""Fit a merge's scales to labelled pauses: weight-space programming with the scales as the only thing trained.

`model.merge` tries a few hand-written scales, each for the whole network. Here the build has the same form,

    build = base + sum over ingredients k and parts g of scale[k, g] * change[k][g]

(a part is one encoder layer or one other module, see `weightspace.group_of`), and the few dozen scales are found by
gradient descent on the end-of-turn loss. No weight moves on its own: the build stays in the space the trained runs
span, so it can only re-balance what those runs learned, layer by layer.

The scales are fitted on labelled pauses no ingredient trained on (validation sets), so they must not be judged on
the same pauses. Every set is cut in two halves by recording (by speaker, or by clip, where a set has too few
recordings); scales fitted on one half are scored on the other, and those are the numbers reported. `all.pt` is the
same fit on both halves: the build to keep when the cross-fitted numbers pass.

    PYTHONPATH=training:python .venv-train/bin/python -m model.fit_merge --base runs/v4-phone/start.pt \
        --ingredients "repaired=runs/v7-repair2/last.pt:0.7,phone=runs/v4-phone/best.pt:0.2" --heads-from repaired \
        --reference runs/ws-v7-final/best.pt --sets smart_turn,perit_silence --out runs/fit-merge --device mps

An ingredient can be someone else's model: an ONNX file of the same network (see `model.outside`; only its tensors
are read). Named `name@encoder`, only its encoder is taken, for a model that was trained from the same Whisper
weights but not from our base. `--weights smart_turn=3` draws a set's pauses three times as often.

Writes a.pt, b.pt, all.pt (state dicts), halves.json (which half each recording is in) and report.json / report.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.utils.data import DataLoader

from . import outside
from .data import PauseDataset
from .losses import masked_bce
from .metrics import binary_report
from .network import net_for
from .integrity import SplitGuard
from .weightspace import require_compatible
from .train import NEW_HEADS, collate, pick_device
from .weightspace import State, group_of, task_vector


class Mix:
    """base + sum of scale[ingredient, part] * change[ingredient][part]; `scales` is the only tensor with a gradient.
    `by`: "group" (one scale for each part of the network) or "tensor" (one for each weight tensor)."""

    def __init__(self, base: State, states: dict[str, State], start: dict[str, float], heads_from: str | None = None,
                 skip: tuple[str, ...] = NEW_HEADS, by: str = "group", device: torch.device | str = "cpu"):
        self.names = list(states)
        for state in states.values():
            require_compatible(base, state)
        vectors = {name: task_vector(base, state, skip) for name, state in states.items()}
        self.moved = [n for n in base if all(n in vector for vector in vectors.values())]  # the network's own order
        part = group_of if by == "group" else str
        self.parts = list(dict.fromkeys(part(n) for n in self.moved))
        self.column = {n: self.parts.index(part(n)) for n in self.moved}
        self.fixed = {n: t.to(device) for n, t in base.items()}
        if heads_from:  # heads that started from random weights have no base: copied whole from one run
            self.fixed.update({n: t.to(device) for n, t in states[heads_from].items() if n.startswith(skip)})
        self.changes = {n: torch.stack([vectors[k][n] for k in self.names]).to(device) for n in self.moved}
        self.start = torch.tensor([[float(start[k])] * len(self.parts) for k in self.names], device=device)
        self.scales = self.start.clone().requires_grad_(True)

    def weights(self) -> dict[str, torch.Tensor]:
        out = dict(self.fixed)
        for n in self.moved:
            change = self.changes[n]
            scale = self.scales[:, self.column[n]].view(-1, *[1] * (change.dim() - 1))
            out[n] = self.fixed[n] + (scale * change).sum(0)
        return out

    def state(self) -> State:
        with torch.no_grad():
            return {n: t.detach().cpu().clone() for n, t in self.weights().items()}

    def table(self) -> dict[str, dict[str, float]]:
        scales = self.scales.detach().cpu()
        return {k: {p: round(float(scales[i, j]), 3) for j, p in enumerate(self.parts)} for i, k in enumerate(self.names)}


def fit(mix: Mix, model: torch.nn.Module, features: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor,
        steps: int, batch: int = 32, lr: float = 0.01, pull: float = 0.001, seed: int = 0) -> list[float]:
    """Gradient descent on the scales. `weights`: how often each example is drawn (zero: never). `pull` holds the
    scales near where they started, which settles ingredients that say nearly the same thing. Returns the losses."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam([mix.scales], lr=lr)
    device = mix.scales.device
    model.eval()
    losses = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / steps))
        index = torch.multinomial(weights, batch, replacement=True, generator=generator)
        outputs = functional_call(model, mix.weights(), (features[index].to(device, torch.float32),))
        loss = masked_bce(outputs["end_of_turn"], targets[index].to(device, torch.float32))
        if loss is None:
            continue
        optimizer.zero_grad(set_to_none=True)
        (loss + pull * ((mix.scales - mix.start) ** 2).sum()).backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def unit(record: dict, by: str) -> str:
    return {"session": str(record.get("session")), "speaker": str(record.get("speaker_global") or record.get("speaker")),
            "clip": str(record["id"])}[by]


def split(records: list[dict], known: dict[str, str]) -> tuple[str, list[str]]:
    """The half ("a" or "b") of every record. Units are recordings when the set has at least four, else speakers when
    it has at least two, else single clips. A unit already in `known` (the same recordings in another set) keeps its
    half; the others go, largest first, to the half that is smaller so far. `known` is updated."""
    by = "session" if len({unit(r, "session") for r in records}) >= 4 else "speaker" if len({unit(r, "speaker") for r in records}) >= 2 else "clip"
    if by == "clip":
        return by, ["ab"[int(hashlib.sha256(unit(r, by).encode()).hexdigest(), 16) % 2] for r in records]
    counts = Counter(unit(r, by) for r in records)
    size = {"a": 0, "b": 0}
    for name, n in counts.items():
        if f"{by}:{name}" in known:
            size[known[f"{by}:{name}"]] += n
    for name, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if f"{by}:{name}" not in known:
            known[f"{by}:{name}"] = min("ab", key=lambda half: size[half])
            size[known[f"{by}:{name}"]] += n
    return by, [known[f"{by}:{unit(r, by)}"] for r in records]


def ingredient(name: str, path: str, base: State) -> tuple[State, float | None]:
    """(a run's state dict, None), or for an ONNX file (the base with that file's tensors, its distance from the base)."""
    if not path.endswith(".onnx"):
        return torch.load(Path(path).expanduser(), map_location="cpu"), None
    parts = ("encoder.",) if name.endswith("@encoder") else outside.SMART_TURN_PARTS
    return outside.state(Path(path).expanduser(), base, parts)


def draws(sets: list[str], halves: np.ndarray, targets: torch.Tensor, chosen: str, weight: dict[str, float]) -> torch.Tensor:
    """How often each pause is drawn when fitting on the halves in `chosen`: every set counts the same whatever its
    size, times its `weight`; pauses without a label and pauses of the other half are never drawn."""
    used = [h in chosen and not math.isnan(float(t)) for h, t in zip(halves, targets)]
    count = Counter(s for s, keep in zip(sets, used) if keep)
    return torch.tensor([weight.get(s, 1.0) / count[s] if keep else 0.0 for s, keep in zip(sets, used)])


@torch.no_grad()
def scores(model: torch.nn.Module, state: State, features: torch.Tensor, device: torch.device, batch: int = 64) -> np.ndarray:
    model.load_state_dict(state)
    model.eval()
    parts = [torch.sigmoid(model(features[i:i + batch].to(device, torch.float32))["end_of_turn"]).float().cpu()
             for i in range(0, len(features), batch)]
    return torch.cat(parts).numpy()


def held_out(probabilities: np.ndarray, targets: np.ndarray, sets: list[str], halves: np.ndarray, which: dict[str, np.ndarray]) -> dict:
    """Per set: the mean over the two halves of the scores on that half. `which[half]`: the probabilities to read on
    that half (for a fitted build, those of the scales fitted on the other half)."""
    out = {}
    for name in dict.fromkeys(sets):
        rows = []
        for half in "ab":
            keep = (np.array(sets) == name) & (halves == half)
            rows.append(binary_report(which[half][keep], targets[keep]))
        mean = lambda key: float(np.mean([r[key] for r in rows])) if all(r[key] is not None for r in rows) else None
        out[name] = {"n": sum(r["n"] for r in rows), "auroc": mean("auroc"), "false_cutoff_rate": mean("false_cutoff_rate")}
    return out


def markdown(report: dict) -> str:
    lines = [f"# Fitted merge: {report['out']}", "",
             f"Ingredients (starting scale): {', '.join(f'{k} ({v:g})' for k, v in report['start'].items())}. "
             f"{report['scales_fitted']} scales, {report['steps']} steps of {report['batch']} pauses; reference: {report['reference']}.", "",
             "Scores on pauses the scales were not fitted on (each half scored by the other half's fit; the base and the "
             "reference on the same halves). False cut-offs: share of unfinished pauses at or above the threshold that catches 90% of turn ends.", "",
             "| Set | Pauses | Base AUROC | Reference | Fitted | Base cut-offs | Reference | Fitted |", "|---|---|---|---|---|---|---|---|"]
    show = lambda v, pattern: "-" if v is None else pattern.format(v)
    for name, base in report["held_out"]["base"].items():
        ref, got = report["held_out"]["reference"][name], report["held_out"]["fitted"][name]
        lines.append(f"| {name} | {base['n']:,} | " + " | ".join(show(r["auroc"], "{:.4f}") for r in (base, ref, got)) + " | "
                     + " | ".join(show(r["false_cutoff_rate"], "{:.1%}") for r in (base, ref, got)) + " |")
    lines += ["", "Loss on the fitted half, before and after: " + ", ".join(f"{h} {v[0]:.4f} -> {v[1]:.4f}" for h, v in report["loss"].items()), "",
              "## Scales of the fit on everything (all.pt)", "", "| Part | " + " | ".join(report["scales"]["all"]) + " |",
              "|---|" + "---|" * len(report["scales"]["all"])]
    for part in next(iter(report["scales"]["all"].values())):
        lines.append(f"| {part} | " + " | ".join(f"{report['scales']['all'][k][part]:.2f}" for k in report["scales"]["all"]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--ingredients", required=True, help="name=checkpoint:starting scale, comma-separated")
    parser.add_argument("--heads-from", default=None, help="the ingredient whose new heads are copied whole")
    parser.add_argument("--reference", required=True, help="the build to beat (a state dict)")
    parser.add_argument("--sets", required=True, help="manifest directories under --manifest-root; their val.jsonl is used")
    parser.add_argument("--manifest-root", default="training/data/manifests", type=Path)
    parser.add_argument("--data-dir", default="training/data", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--pull", type=float, default=0.001)
    parser.add_argument("--by", default="group", choices=("group", "tensor"))
    parser.add_argument("--weights", default="", help="set=weight, comma-separated: how much more often a set is drawn")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    device, began = pick_device(args.device), time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    base = torch.load(args.base, map_location="cpu")
    paths, start = {}, {}
    for item in args.ingredients.split(","):
        name, _, rest = item.partition("=")
        path, _, scale = rest.rpartition(":")
        paths[name], start[name] = path, float(scale)
    states, distance = {}, {}
    for name, path in paths.items():
        states[name], distance[name] = ingredient(name, path, base)
        if distance[name] is not None:
            print(f"{name}: outside file, {distance[name]:.1%} from the base in the parts taken", flush=True)
    weight = {name: float(value) for name, value in (item.split("=") for item in args.weights.split(",") if item)}
    reference = torch.load(args.reference, map_location="cpu")

    validation = {name: PauseDataset(args.manifest_root / name / "val.jsonl", args.data_dir)
                  for name in args.sets.split(",")}
    guard = SplitGuard(r for ds in validation.values() for r in ds.records)
    for path in [*paths.values(), args.reference]:
        if Path(path).suffix != ".onnx":
            guard.checkpoint(Path(path))
    known: dict[str, str] = {}
    features, targets, sets, halves, how = [], [], [], [], {}
    for name, data in validation.items():
        how[name], half = split(data.records, known)
        for batch in DataLoader(data, batch_size=64, num_workers=args.workers, collate_fn=collate):
            features.append(batch["input_features"].to(torch.float16))
            targets.append(batch["end_of_turn"].float())
        sets += [name] * len(data)
        halves += half
        print(f"{name}: {len(data)} pauses, halves by {how[name]}: a {half.count('a')}, b {half.count('b')}", flush=True)
    features, targets, halves = torch.cat(features), torch.cat(targets), np.array(halves)
    (args.out / "halves.json").write_text(json.dumps({"by": how, "units": known}, indent=1))

    model = net_for(base).to(device)
    report = {"out": str(args.out), "start": start, "steps": args.steps, "batch": args.batch, "lr": args.lr, "pull": args.pull,
              "by": args.by, "reference": args.reference, "ingredients": paths, "outside_distance": distance, "weights": weight,
              "loss": {}, "scales": {}}
    probabilities = {}
    for label, chosen in (("a", "a"), ("b", "b"), ("all", "ab")):
        mix = Mix(base, states, start, args.heads_from, by=args.by, device=device)
        losses = fit(mix, model, features, targets, draws(sets, halves, targets, chosen, weight), args.steps, args.batch, args.lr, args.pull, args.seed)
        report["loss"][label] = [float(np.mean(losses[:25])), float(np.mean(losses[-25:]))]
        report["scales"][label], report["scales_fitted"] = mix.table(), mix.scales.numel()
        torch.save(mix.state(), args.out / f"{label}.pt")
        probabilities[label] = scores(model, mix.state(), features, device)
        print(f"fit on {label}: loss {report['loss'][label][0]:.4f} -> {report['loss'][label][1]:.4f} ({round(time.time() - began)} s)", flush=True)
    probabilities["base"], probabilities["reference"] = scores(model, base, features, device), scores(model, reference, features, device)
    y = targets.numpy()
    report["held_out"] = {"base": held_out(probabilities["base"], y, sets, halves, {"a": probabilities["base"], "b": probabilities["base"]}),
                          "reference": held_out(probabilities["reference"], y, sets, halves, {"a": probabilities["reference"], "b": probabilities["reference"]}),
                          "fitted": held_out(probabilities["a"], y, sets, halves, {"a": probabilities["b"], "b": probabilities["a"]})}
    report["seconds"] = round(time.time() - began)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    (args.out / "report.md").write_text(markdown(report))
    print(markdown(report), flush=True)


if __name__ == "__main__":
    main()
