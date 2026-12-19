"""Side skills: small heads that read facts about the caller's audio from the body's summary of a clip.

The body (the Whisper encoder and the pooling) turns a clip into 384 numbers. A side skill is one small head fitted
on those numbers with the body frozen, so adding one cannot change turn detection. Skills and where their labels
come from:

    language    which language is spoken           the `language` of Smart Turn's clips (corpus smart_turn is English)
    phone_line  the audio came through a phone line   a clip as recorded or through wideband Opus (an app call) is 0; the
                                                   same clip through a simulated line or a real phone codec is 1
    noise       the audio is noisy                 a clip as recorded is 0, the same clip with noise at 0-15 dB is 1
    rate        speaking rate, syllables a second  `speaking_rate` in the manifest (prepare_derived.py rate)
    complete    the sentence is complete           the end-of-turn label of Smart Turn's clips, which means just that
                                                   (a clip cut mid-sentence or ending on "um" is 0)

    python -m model.skills --checkpoint runs/x/best.pt --skill language --per-class 400 --out runs/skills-x \
        --manifests training/data/manifests/smart_turn,training/data/manifests/smart_turn_hin,training/data/manifests/smart_turn_others
    python -m model.skills --checkpoint runs/x/best.pt --skill phone_line --limit 3000 --out runs/skills-x \
        --manifests training/data/manifests/perit_silence,training/data/manifests/smart_turn \
        --real-clean training/data/manifests/perit_silence --real-line training/data/manifests/perit_silence_g723

A head fitted on made-up differences must also be right on recordings: `--real-clean/--real-line` (binary skills)
and `--real-classes "eng=dir,dir;hin=dir"` (language) score the fitted head on clips whose answer is known from
where they come from (validation clips only).

Writes <out>/skills.pt ({skill: {"state", "kind", "classes", "mean", "std", "body", "metrics"}}; the other skills
in the file are kept) and <out>/<skill>.md. A head is only valid for the body that made its summaries (`body`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .augment import noise, phone_line
from .codecs import narrow_codec, wide_codec
from .data import PauseDataset
from .headfit import body_id, summarize
from .metrics import auroc
from .integrity import dataset_key, fingerprint, input_version, SplitGuard
from .network import head, load_checkpoint
from .train import parse_manifests, pick_device

Transform = Callable[[np.ndarray, np.random.Generator], np.ndarray] | None


def loud_noise(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return noise(audio, rng, (0.0, 15.0))


@dataclass(frozen=True)
class Skill:
    kind: str                                              # "classes", "binary" or "number"
    variants: tuple[tuple[Transform, float | None], ...]   # (what is done to the clip, the label it gives; None = from the record)


SKILLS = {
    "language": Skill("classes", ((None, None),)),
    "phone_line": Skill("binary", ((None, 0.0), (wide_codec, 0.0), (phone_line, 1.0), (narrow_codec, 1.0))),
    "noise": Skill("binary", ((None, 0.0), (loud_noise, 1.0))),
    "rate": Skill("number", ((None, None),)),
    "complete": Skill("binary", ((None, None),)),
    "request_stable": Skill("binary", ((None, None),)),
}
COMPLETE_CORPORA = ("smart_turn", "smart_turn_hin", "smart_turn_others")  # their end_of_turn says "the sentence is complete"


def label_of(skill: str, record: dict):
    """The record's own label for a skill, or None when it has none."""
    if skill == "language":
        return record.get("language") or ("eng" if record.get("corpus") == "smart_turn" else None)
    if skill == "rate":
        return record.get("speaking_rate")
    if skill == "request_stable":
        # Explicit supervision only. Sentence completion alone cannot label intent stability.
        return record.get("request_stable")
    if skill == "complete":
        known = record.get("corpus") in COMPLETE_CORPORA and record.get("end_of_turn") is not None
        return float(record["end_of_turn"]) if known else None
    return 0.0  # skills labelled by what is done to the clip can use every clip


def order(record: dict) -> str:
    return hashlib.sha1(str(record.get("id")).encode()).hexdigest()


def pick(records: list[dict], skill: str, per_class: int | None, limit: int | None) -> list[dict]:
    """The labelled records, in a fixed shuffled order: at most `per_class` of each class, at most `limit` in all."""
    kept = sorted((r for r in records if label_of(skill, r) is not None), key=order)
    if per_class and SKILLS[skill].kind == "classes":
        seen: dict[str, int] = {}
        chosen = []
        for r in kept:
            seen[label_of(skill, r)] = seen.get(label_of(skill, r), 0) + 1
            if seen[label_of(skill, r)] <= per_class:
                chosen.append(r)
        kept = chosen
    return kept[:limit] if limit else kept


def targets(skill: str, records: list[dict], fixed: float | None, classes: list[str]) -> torch.Tensor:
    if fixed is not None:
        return torch.full((len(records),), fixed)
    if SKILLS[skill].kind == "classes":
        return torch.tensor([classes.index(label_of(skill, r)) for r in records])
    return torch.tensor([float(label_of(skill, r)) for r in records])


def measure(kind: str, outputs: torch.Tensor, y: torch.Tensor, classes: list[str], mean: float = 0.0, std: float = 1.0) -> dict:
    """What a head is judged on: `score` is accuracy (classes), AUROC (binary) or correlation (number)."""
    if kind == "classes":
        predicted = outputs.argmax(-1)
        recall = {name: float((predicted[y == i] == i).float().mean()) for i, name in enumerate(classes) if (y == i).any()}
        accuracy = float((predicted == y).float().mean())
        return {"n": len(y), "score": accuracy, "accuracy": accuracy, "mean_recall": float(np.mean(list(recall.values()))),
                "chance": 1 / max(len(recall), 1), "recall": recall}
    if kind == "binary":
        p = torch.sigmoid(outputs.squeeze(-1)).numpy()
        area = auroc(p, y.numpy())
        return {"n": len(y), "score": area if area is not None else 0.0, "auroc": area, "accuracy": float(((p >= 0.5) == (y.numpy() >= 0.5)).mean())}
    predicted = outputs.squeeze(-1) * std + mean
    r = float(torch.corrcoef(torch.stack([predicted, y]))[0, 1]) if len(y) > 2 and float(predicted.std()) > 0 else 0.0
    return {"n": len(y), "score": r, "correlation": r, "mean_error": float((predicted - y).abs().mean()),
            "mean_error_of_always_average": float((y - mean).abs().mean())}


def fit_head(kind: str, train: tuple[torch.Tensor, torch.Tensor], val: tuple[torch.Tensor, torch.Tensor], classes: list[str],
             epochs: int = 40, lr: float = 1e-3, weight_decay: float = 1e-2, batch: int = 256, seed: int = 0) -> dict:
    """Fit one head on summaries; the best epoch on validation is kept."""
    torch.manual_seed(seed)
    x, y = train
    mean, std = (float(y.mean()), float(y.std()) or 1.0) if kind == "number" else (0.0, 1.0)
    model = head(x.shape[1], len(classes) if kind == "classes" else 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * max(1, -(-len(x) // batch)))

    def loss_of(outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if kind == "classes":
            return F.cross_entropy(outputs, target)
        if kind == "binary":
            return F.binary_cross_entropy_with_logits(outputs.squeeze(-1), target)
        return F.smooth_l1_loss(outputs.squeeze(-1), (target - mean) / std)

    def check() -> dict:
        model.eval()
        with torch.no_grad():
            return measure(kind, model(val[0]), val[1], classes, mean, std)

    best, best_state, best_epoch = check(), {k: v.clone() for k, v in model.state_dict().items()}, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for index in torch.randperm(len(x)).split(batch):
            optimizer.zero_grad(); loss_of(model(x[index]), y[index]).backward(); optimizer.step(); schedule.step()
        now = check()
        if now["score"] > best["score"]:
            best, best_state, best_epoch = now, {k: v.clone() for k, v in model.state_dict().items()}, epoch
    model.load_state_dict(best_state)
    return {"model": model.eval(), "metrics": best, "best_epoch": best_epoch, "mean": mean, "std": std}


def save(path: Path, name: str, entry: dict) -> dict:
    """Add or replace one skill in the skills file; the others stay."""
    skills = torch.load(path) if path.exists() else {}
    skills[name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(skills, path)
    return skills


def markdown(name: str, kind: str, body: str, counts: dict, results: dict[str, dict]) -> str:
    lines = [f"# Side skill: {name}", "", f"- Kind: {kind}; body {body}; fitted on {counts['train']:,} clips, best epoch {counts['best_epoch']}", ""]
    for check, m in results.items():
        if kind == "classes":
            lines += [f"## {check} ({m['n']:,} clips)", "", f"Accuracy {m['accuracy']:.1%}; mean recall over classes {m['mean_recall']:.1%}; "
                      f"chance {m['chance']:.1%}.", "", "| Class | Recall |", "|---|---|"]
            lines += [f"| {c} | {r:.1%} |" for c, r in sorted(m["recall"].items(), key=lambda item: item[1])] + [""]
        elif kind == "binary":
            lines += [f"## {check} ({m['n']:,} clips)", "", f"AUROC {m['auroc']:.3f}; accuracy at 0.5: {m['accuracy']:.1%}.", ""]
        else:
            lines += [f"## {check} ({m['n']:,} clips)", "", f"Correlation with the true value {m['correlation']:.2f}; mean error {m['mean_error']:.2f} "
                      f"(always guessing the average: {m['mean_error_of_always_average']:.2f}).", ""]
    return "\n".join(lines)


def clips(records: list[dict], data_dir: Path, transform: Transform) -> PauseDataset:
    """A dataset over records that are already chosen (no manifest to read)."""
    dataset = PauseDataset.__new__(PauseDataset)
    dataset.records, dataset.data_dir, dataset.augment, dataset.seed, dataset.complete_corpora = records, data_dir, transform, 0, ()
    return dataset


def gather(model, skill: str, records: list[dict], data_dir: Path, classes: list[str], cache: Path, device, workers: int):
    """Summaries and labels of `records` under each of the skill's variants."""
    xs, ys = [], []
    key = fingerprint(input_version("skills", "codecs", "headfit"), dataset_key(records, data_dir), body_id(model))
    for number, (transform, fixed) in enumerate(SKILLS[skill].variants):
        path = cache / f"{skill}-{number}-{key}.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(summarize(model, clips(records, data_dir, transform), device, workers=workers)["pooled"], path)
            print("summarized", path.name, len(records), flush=True)
        xs.append(torch.load(path)); ys.append(targets(skill, records, fixed, classes))
    return torch.cat(xs), torch.cat(ys)


def real_groups(args, kind: str, classes: list[str]) -> list[tuple[float | int, str]]:
    """(the answer, the manifest directories whose clips have that answer) for the check on recordings."""
    if kind == "binary" and args.real_clean and args.real_line:
        return [(0.0, args.real_clean), (1.0, args.real_line)]
    if kind == "classes" and args.real_classes:
        groups = [spec.partition("=")[::2] for spec in args.real_classes.split(";") if spec]
        unknown = [name for name, _ in groups if name not in classes]
        if unknown:
            raise ValueError(f"--real-classes names classes the head does not have: {', '.join(unknown)}")
        return [(classes.index(name), dirs) for name, dirs in groups]
    return []


def real_check(model, fitted, kind: str, groups: list[tuple[float | int, str]], classes: list[str], data_dir: Path, device,
               workers: int, limit: int) -> dict:
    """The fitted head on recordings whose answer is known from where they come from (never used for fitting):
    each set's validation clips only."""
    xs, ys = [], []
    for answer, spec in groups:
        files = [d / "val.jsonl" for d, _ in parse_manifests(spec)]
        for path in files:
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing real validation data {path}. Test sets cannot be used for fitting")
        real = sorted((r for path in files for r in rows(path)), key=order)[:limit]
        xs.append(summarize(model, clips(real, data_dir, None), device, workers=workers)["pooled"])
        ys.append(torch.full((len(real),), answer))
    with torch.no_grad():
        result = measure(kind, fitted(torch.cat(xs)), torch.cat(ys), classes)
    if kind == "classes":
        result["chance"] = 1 / len(classes)  # the head chooses among all its classes, not only those checked
    return result


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--skill", required=True, choices=sorted(SKILLS))
    parser.add_argument("--manifests", required=True, help="directories with train.jsonl and val.jsonl")
    parser.add_argument("--real-clean", default="", help="binary skills: manifests whose validation clips are real negatives")
    parser.add_argument("--real-line", default="", help="binary skills: manifests whose validation clips are real positives")
    parser.add_argument("--real-classes", default="", help='language: "eng=dir,dir;hin=dir", recordings known to be in that language')
    parser.add_argument("--per-class", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="most training clips (before variants)")
    parser.add_argument("--val-limit", type=int, default=2000)
    parser.add_argument("--data-dir", default="training/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device, out, data_dir = pick_device(args.device), Path(args.out), Path(args.data_dir)
    model = load_checkpoint(args.checkpoint)
    skill, dirs = SKILLS[args.skill], [path for path, _ in parse_manifests(args.manifests)]
    train = pick([r for d in dirs for r in rows(d / "train.jsonl")], args.skill, args.per_class, args.limit)
    val = pick([r for d in dirs for r in rows(d / "val.jsonl")], args.skill, args.per_class, args.val_limit)
    classes = sorted({label_of(args.skill, r) for r in train}) if skill.kind == "classes" else []
    val = [r for r in val if skill.kind != "classes" or label_of(args.skill, r) in classes]
    if skill.kind == "binary" and len(skill.variants) == 1:
        for split in (train, val):
            if {label_of(args.skill, r) for r in split} != {0., 1.}:
                raise ValueError(f"{args.skill} needs positive and negative labels in both splits")
    if not train or not val:
        raise ValueError(f"{args.skill} needs labelled train and validation clips")
    guard = SplitGuard(val)
    guard.check_rows(train)
    guard.checkpoint(Path(args.checkpoint))
    cache = out / "summaries"
    fitted = fit_head(skill.kind, gather(model, args.skill, train, data_dir, classes, cache, device, args.workers),
                      gather(model, args.skill, val, data_dir, classes, cache, device, args.workers), classes, epochs=args.epochs)
    results = {"validation": fitted["metrics"]}
    groups = real_groups(args, skill.kind, classes)
    if groups:
        results["real recordings"] = real_check(model, fitted["model"], skill.kind, groups, classes, data_dir, device, args.workers,
                                                args.val_limit)
    entry = {"state": fitted["model"].state_dict(), "kind": skill.kind, "classes": classes, "mean": fitted["mean"], "std": fitted["std"],
             "body": body_id(model), "metrics": results}
    save(out / "skills.pt", args.skill, entry)
    report = markdown(args.skill, skill.kind, entry["body"], {"train": len(train) * len(skill.variants), "best_epoch": fitted["best_epoch"]}, results)
    (out / f"{args.skill}.md").write_text(report)
    (out / f"{args.skill}.json").write_text(json.dumps({"skill": args.skill, "checkpoint": args.checkpoint, "classes": classes, "results": results}, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
