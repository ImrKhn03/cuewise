"""Teach Cuewise a skill from another model: the teacher answers on our audio, a normal run learns the answers.

    PYTHONPATH=training:python .venv-train/bin/python -m model.teach --teacher runs/x/best.pt \
        --manifest training/data/manifests/otospeech_task --data-dir training/data \
        --out training/data/manifests/taught_x

The teacher is used as a black box: only its answers are read, never its weights, so it can be any network.
Writes <out>/train.jsonl with the same events and the true labels replaced by the teacher's answers
(probabilities for end_of_turn and will_continue, the most likely class for the floor; labels of heads the
teacher does not answer are left as they are), <out>/val.jsonl copied
unchanged (true labels, so what the student learned is measured against the truth) and <out>/teacher.json
(the teacher's file and SHA-256, and how well its answers match the true labels where the source has them).
Train on <out> with `model.train` as on any manifest; that run is then an ordinary ingredient for `model.merge`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cuewise._whisper_features import compute_whisper_log_mel_features

from .data import FLOOR_CLASSES, IGNORE, PauseDataset, labels, left_pad
from .metrics import auroc
from .network import load_checkpoint

BINARY = ("end_of_turn", "will_continue")


class Teacher(Protocol):
    prepare: Callable[[np.ndarray], np.ndarray]
    """One clip (16 kHz mono) -> the teacher's input. Runs in loader workers, so it must not hold the model."""

    def answer(self, inputs: torch.Tensor) -> dict[str, np.ndarray]:
        """A batch of inputs -> probabilities per head ("end_of_turn", "will_continue": one each; "floor": one
        per FLOOR_CLASSES). A teacher answers only the heads it knows."""


def whisper_input(audio: np.ndarray) -> np.ndarray:
    return compute_whisper_log_mel_features(left_pad(audio), do_normalize=True).astype(np.float32)


class CheckpointTeacher:
    """One of our own checkpoints as the teacher."""
    prepare = staticmethod(whisper_input)

    def __init__(self, checkpoint: str | Path, device: str | torch.device = "cpu"):
        self.model, self.device = load_checkpoint(checkpoint).to(device).eval(), device

    @torch.no_grad()
    def answer(self, inputs: torch.Tensor) -> dict[str, np.ndarray]:
        out = self.model(inputs.to(self.device))
        return {"end_of_turn": torch.sigmoid(out["end_of_turn"]).float().cpu().numpy(),
                "will_continue": torch.sigmoid(out["will_continue"]).float().cpu().numpy(),
                "floor": torch.softmax(out["floor"], -1).float().cpu().numpy()}


class Clips(Dataset):
    """The audio of each event as the teacher wants it, without augmentation."""

    def __init__(self, pauses: PauseDataset, prepare: Callable[[np.ndarray], np.ndarray]):
        self.pauses, self.prepare = pauses, prepare

    def __len__(self) -> int:
        return len(self.pauses)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.prepare(self.pauses.audio(self.pauses.records[index])))


def ask(teacher: Teacher, clips: Dataset, batch: int = 32, workers: int = 0) -> dict[str, np.ndarray]:
    """The teacher's answers for every clip, in order."""
    parts: dict[str, list[np.ndarray]] = {}
    for inputs in DataLoader(clips, batch_size=batch, num_workers=workers):
        for head, values in teacher.answer(inputs).items():
            parts.setdefault(head, []).append(np.asarray(values))
    return {head: np.concatenate(values) for head, values in parts.items()}


def relabel(record: dict, answer: dict, teacher: str) -> dict:
    """The event with the teacher's answers in place of the true ones.

    Which questions an event is asked comes from the event itself (a pause: end_of_turn and will_continue; an
    overlap: the floor class), read here from which labels the record carries. Their values are discarded."""
    out = dict(record)
    for head in BINARY:
        if record.get(head) is not None and head in answer:
            out[head] = round(float(answer[head]), 4)
    if record.get("overlap_class") and "floor" in answer:
        out["overlap_class"] = FLOOR_CLASSES[int(np.argmax(answer["floor"]))]
    out["taught_by"] = teacher
    return out


def agreement(records: list[dict], answers: dict[str, np.ndarray]) -> dict:
    """How well the teacher's answers match the true labels, where the source has them. A check on the teacher:
    the student never sees these labels."""
    truth = np.array([labels(r) for r in records], dtype=float).reshape(-1, 3)
    out: dict[str, dict] = {}
    for column, head in enumerate(BINARY):
        if head in answers:
            known = ~np.isnan(truth[:, column])
            out[head] = {"n": int(known.sum()), "auroc": auroc(answers[head][known], truth[known, column])}
    if "floor" in answers:
        known = truth[:, 2] != IGNORE
        match = answers["floor"][known].argmax(-1) == truth[known, 2]
        out["floor"] = {"n": int(known.sum()), "accuracy": float(match.mean()) if known.any() else None}
    return out


def teach(teacher: Teacher, name: str, manifest: Path, data_dir: Path, out: Path, batch: int = 32,
          workers: int = 0, limit: int | None = None) -> dict:
    """Write the taught manifest to `out`; returns the summary that goes into teacher.json."""
    pauses = PauseDataset(manifest / "train.jsonl", data_dir, limit=limit)  # the events training would use
    answers = ask(teacher, Clips(pauses, teacher.prepare), batch, workers)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w") as handle:
        for index, record in enumerate(pauses.records):
            handle.write(json.dumps(relabel(record, {head: values[index] for head, values in answers.items()}, name)) + "\n")
    if (manifest / "val.jsonl").exists():
        shutil.copyfile(manifest / "val.jsonl", out / "val.jsonl")
    return {"teacher": name, "source": str(manifest), "examples": len(pauses), "heads": sorted(answers),
            "agreement_with_true_labels": agreement(pauses.records, answers)}


def main() -> None:
    from .train import pick_device
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True, help="a Cuewise checkpoint (state dict)")
    parser.add_argument("--manifest", required=True, help="directory with train.jsonl (and val.jsonl) to be answered")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True, help="directory for the taught manifest")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    checkpoint, started = Path(args.teacher), time.time()
    summary = teach(CheckpointTeacher(checkpoint, pick_device(args.device)), str(checkpoint), Path(args.manifest),
                    Path(args.data_dir), Path(args.out), args.batch, args.workers, args.limit)
    summary = {**summary, "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "seconds": round(time.time() - started)}
    (Path(args.out) / "teacher.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
