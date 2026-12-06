"""Training examples from the M1 manifests (`training/corpus.py` records).

Each record names a WAV file (the speaker's own headset track when available), a window [audio_start,
audio_end] ending at the decision point, and labels. The window is read, augmented, left-padded to 8 s and
turned into the same log-mel features the runtime computes (`cuewise._whisper_features`).
"""
from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from cuewise._whisper_features import compute_whisper_log_mel_features

from .network import FLOOR_CLASSES

RATE, WINDOW = 16_000, 16_000 * 8
FLOOR_INDEX = {"backchannel": 0, "barge_in": 1, "overlap_other": 2, "other": 2}
IGNORE = -100


def read_window(path: Path, start: float, end: float, channel: int | None = None) -> np.ndarray:
    """Float32 mono samples of [start, end] seconds; times before 0 are silence."""
    with wave.open(str(path), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if rate != RATE or width != 2:
            raise ValueError(f"{path}: expected 16 kHz PCM16, got {rate} Hz, {width * 8}-bit")
        first = max(0, int(round(start * rate)))
        count = max(0, int(round(end * rate)) - first)
        w.setpos(min(first, w.getnframes()))
        pcm = np.frombuffer(w.readframes(count), dtype="<i2").reshape(-1, channels)
    audio = pcm[:, channel or 0].astype(np.float32) / 32768.0
    lead = max(0, int(round(-start * RATE)))
    return np.concatenate([np.zeros(lead, np.float32), audio]) if lead else audio


def left_pad(audio: np.ndarray) -> np.ndarray:
    return audio[-WINDOW:] if len(audio) >= WINDOW else np.pad(audio, (WINDOW - len(audio), 0))


def labels(record: dict) -> tuple[float, float, int]:
    """(end_of_turn, will_continue, floor class); NaN or IGNORE where a label does not apply."""
    def binary(value):
        return math.nan if value is None else float(bool(value))
    floor = FLOOR_INDEX.get(record.get("overlap_class") or "", IGNORE)
    return binary(record.get("end_of_turn")), binary(record.get("will_continue")), floor


class PauseDataset(Dataset):
    def __init__(self, manifest: str | Path, data_dir: str | Path,
                 augment: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None,
                 limit: int | None = None, seed: int = 0):
        with open(manifest) as handle:
            self.records = [json.loads(line) for line in handle if line.strip()]
        if limit is not None:
            self.records = self.records[:limit]
        self.data_dir, self.augment, self.seed = Path(data_dir), augment, seed

    def __len__(self) -> int:
        return len(self.records)

    def audio(self, record: dict) -> np.ndarray:
        own = record.get("ihm_path")
        path = self.data_dir / (own or record["audio_path"])
        channel = None if own else record.get("audio_channel")
        return read_window(path, record["audio_start"], record["audio_end"], channel)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        audio = self.audio(record)
        if self.augment is not None:
            audio = self.augment(audio, np.random.default_rng((self.seed, index, torch.initial_seed() % 2**31)))
        features = compute_whisper_log_mel_features(left_pad(audio), do_normalize=True).astype(np.float32)
        end_of_turn, will_continue, floor = labels(record)
        return {"input_features": torch.from_numpy(features), "end_of_turn": torch.tensor(end_of_turn),
                "will_continue": torch.tensor(will_continue), "floor": torch.tensor(floor),
                "id": record.get("id", str(index))}


__all__ = ["FLOOR_CLASSES", "IGNORE", "PauseDataset", "labels", "left_pad", "read_window"]
