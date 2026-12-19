"""Fisher-weighted merging: each weight moves toward a tuned run only as far as the new skill needs it and the
skills to protect allow.

Plain task arithmetic moves every weight by the same share of its change (base + scale * (tuned - base)), so a
skill the tuned run never practised (other languages, Smart Turn's own clips) is lost in proportion. Here weight
i moves by

    scale * change_i * S_i / (S_i + strength * P_i)

S is how strongly the tuned model's loss on the skill's own data reacts to weight i (the diagonal of the Fisher
information: the mean squared gradient). P is the same for the base model on the data to protect. Both are
divided by their mean, so strength 1 treats them alike and strength 0 is plain task arithmetic. This is Fisher
merging (Matena & Raffel, 2022) of the base and one tuned run, written as a change to the base.

Heads the base never trained (will-continue, floor, complete) are copied whole from the tuned run.

    python -m model.protect --base runs/v4-phone/start.pt --tuned runs/v3-pilot/best.pt \
        --skill training/data/manifests/perit,training/data/manifests/otospeech_task \
        --protect training/data/manifests/smart_turn,training/data/manifests/smart_turn_hin \
        --validate training/data/manifests/smart_turn,training/data/manifests/smart_turn_hin,training/data/manifests/perit \
        --scales 0.7,1.0 --strengths 0,0.3,1,3 --out runs/protect-calls

Validation only. Writes <out>/protect.json, report.md and one checkpoint per candidate in <out>/candidates/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from .data import PauseDataset
from .losses import cuewise_loss
from .merge import cached
from .network import CuewiseNet, net_for
from .integrity import fingerprint, dataset_key, input_version, sha, SplitGuard, train_files
from .weightspace import require_compatible
from .train import collate, parse_manifests, pick_device, score, val_sets, validate
from .weightspace import State, apply, task_vector

FRESH_HEADS = ("continue_head.", "floor_head.", "complete_head.")
EPS = 1e-8


def fisher(model: CuewiseNet, loader: DataLoader, device: torch.device, examples: int) -> State:
    """Mean squared gradient of the training loss over about `examples` clips, for every weight that gets one."""
    model.to(device).eval()  # no dropout: the sensitivity of the model as it is used
    total = {name: torch.zeros_like(p, device="cpu") for name, p in model.named_parameters()}
    batches = seen = 0
    for batch in loader:
        model.zero_grad()
        outputs = model(batch["input_features"].to(device))
        loss, parts = cuewise_loss(outputs, {k: v.to(device) for k, v in batch.items() if k != "id"})
        if parts:
            loss.backward()
            for name, p in model.named_parameters():
                if p.grad is not None:
                    total[name] += p.grad.detach().cpu() ** 2
            batches += 1
        seen += len(batch["id"])
        if seen >= examples:
            break
    return {name: value / max(batches, 1) for name, value in total.items()}


def normalised(sensitivity: State) -> State:
    """Divided by the mean over all weights, so two sensitivities from different data can be compared."""
    mean = sum(float(v.sum()) for v in sensitivity.values()) / sum(v.numel() for v in sensitivity.values())
    return {name: value / max(mean, EPS) for name, value in sensitivity.items()}


def protected(change: State, skill: State, protect: State, strength: float) -> State:
    """The change with each weight's share: S / (S + strength * P). Tensors without a sensitivity move in full."""
    out = {}
    for name, delta in change.items():
        if strength > 0 and name in skill and name in protect:
            out[name] = delta * (skill[name] + EPS) / (skill[name] + strength * protect[name] + EPS)
        else:
            out[name] = delta.clone()
    return out


def build(base: State, tuned: State, skill: State, protect: State, scale: float, strength: float) -> State:
    """The merged weights: protected change at `scale`; the heads the base never trained come whole from `tuned`."""
    change = protected(task_vector(base, tuned, FRESH_HEADS), skill, protect, strength)
    state = apply(base, {name: scale * delta for name, delta in change.items()})
    for name in tuned:
        if name.startswith(FRESH_HEADS):
            state[name] = tuned[name].clone()
    return state


def share_moved(base: State, tuned: State, state: State) -> float:
    """How much of the tuned run's change the build kept (1 = all of it), by size, fresh heads left out."""
    names = [n for n in base if not n.startswith(FRESH_HEADS) and base[n].is_floating_point()]
    full = sum(float(((tuned[n] - base[n]) ** 2).sum()) for n in names) ** 0.5
    kept = sum(float(((state[n] - base[n]) ** 2).sum()) for n in names) ** 0.5
    return kept / max(full, EPS)


def markdown(rows: list[dict], sets: list[str]) -> str:
    lines = ["| Build | Share of the change kept | Score | " + " | ".join(sets) + " |", "|---|---|---|" + "---|" * len(sets)]
    for row in rows:
        lines.append(f"| {row['label']} | {row['moved']:.2f} | {row['score']:.4f} | " + " | ".join(
            f"{row['sets'][name]:.4f}" + (f" ({row['cutoffs'][name]:.1%})" if row["cutoffs"].get(name) is not None else "")
            for name in sets) + " |")
    return ("Set columns: mean AUROC of the turn heads, and in brackets the false cut-offs at the threshold that "
            "catches 90% of turn ends.\n\n" + "\n".join(lines) + "\n")


def sensitivity(name: str, state: State, manifests: str, args, device: torch.device, complete_head: bool) -> State:
    """Sensitivity of `state` on the training split of `manifests`, cached in <out>/fisher-<name>.pt."""
    sets = [PauseDataset(p / "train.jsonl", Path(args.data_dir)) for p, _ in parse_manifests(manifests)]
    key = fingerprint(input_version("protect"), sha(Path(args.tuned if name == "skill" else args.base)),
                      args.examples, args.batch, [dataset_key(ds.records, ds.data_dir) for ds in sets])
    path = Path(args.out) / f"fisher-{name}-{key}.pt"
    if path.exists():
        return torch.load(path)
    model = net_for(state)
    model.load_state_dict(state)
    loader = DataLoader(ConcatDataset(sets), batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate,
                        generator=torch.Generator().manual_seed(0))
    result = normalised(fisher(model, loader, device, args.examples))
    torch.save(result, path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--tuned", required=True)
    parser.add_argument("--skill", required=True, help="manifest directories of the tuned run's own data")
    parser.add_argument("--protect", required=True, help="manifest directories of the data whose skill must survive")
    parser.add_argument("--validate", required=True)
    parser.add_argument("--scales", default="0.7,1.0")
    parser.add_argument("--strengths", default="0,0.3,1,3")
    parser.add_argument("--examples", type=int, default=1500, help="clips per sensitivity estimate")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--data-dir", default="training/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch's default)")
    parser.add_argument("--no-references", action="store_true", help="skip the base and tuned rows (more rows for an earlier table)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    out = Path(args.out)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    base, tuned = torch.load(args.base, map_location="cpu"), torch.load(args.tuned, map_location="cpu")
    require_compatible(base, tuned)
    complete_head = any(k.startswith("complete_head.") for k in tuned)
    began = time.time()
    skill = sensitivity("skill", tuned, args.skill, args, device, complete_head)
    protect = sensitivity("protect", base, args.protect, args, device, complete_head)
    print(f"sensitivities ready after {time.time() - began:.0f} s", flush=True)

    sets = val_sets(parse_manifests(args.validate), Path(args.data_dir), None)
    guard = SplitGuard(r for ds in sets.values() for r in ds.records)
    guard.checkpoint(Path(args.tuned))
    guard.check(train_files(args.skill) | train_files(args.protect))
    loaders = cached({name: DataLoader(ds, batch_size=32, num_workers=args.workers, collate_fn=collate) for name, ds in sets.items()})
    model = net_for(base).to(device)
    rows = []

    def row(label: str, state: State, **extra) -> None:
        model.load_state_dict(state)
        result = validate(model, loaders, device)
        cutoffs = {name: r.get("end_of_turn", {}).get("false_cutoff_rate") for name, r in result["val_sets"].items()}
        rows.append({"label": label, "score": result["score"], "moved": share_moved(base, tuned, state), **extra,
                     "sets": {name: score(r) for name, r in result["val_sets"].items()}, "cutoffs": cutoffs})
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "cutoffs"}), flush=True)
        (out / "protect.json").write_text(json.dumps({"args": vars(args), "seconds": round(time.time() - began), "rows": rows}, indent=2))
        (out / "report.md").write_text(markdown(rows, list(sets)))

    if not args.no_references:
        row("base (fresh heads from the tuned run)", build(base, tuned, skill, protect, 0.0, 0.0))
        row("tuned run alone", tuned)
    for scale in map(float, args.scales.split(",")):
        for strength in map(float, args.strengths.split(",")):
            state = build(base, tuned, skill, protect, scale, strength)
            label = f"scale {scale:g}, strength {strength:g}"
            torch.save(state, out / "candidates" / f"scale{scale:g}-strength{strength:g}.pt")
            row(label, state, scale=scale, strength=strength)
    print(markdown(rows, list(sets)), flush=True)


if __name__ == "__main__":
    main()
