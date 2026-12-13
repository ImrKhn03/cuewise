"""Training examples from the M1 manifests (`training/corpus.py` records).

Each record names an audio file (WAV or FLAC) and a window [audio_start, audio_end] ending at the decision point,
or, for Smart Turn data, a parquet file and row whose whole clip ends at the decision point;
and labels. The speaker's own headset track is used when it is on disk (`ihm_path`, or `ihm_source` once
downloaded); otherwise the room mix (`audio_path`). The window is read, augmented, left-padded to 8 s and turned
into the same log-mel features the runtime computes (`cuewise._whisper_features`).

Pauses that are not "clean" (right after the speaker's own backchannel, or in speech that began in overlap) are
left out by default, as M1's DATA.md recommends for end_of_turn / will_continue training.
"""
from __future__ import annotations

import io
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from cuewise._whisper_features import compute_whisper_log_mel_features

from .augment import landline
from .network import FLOOR_CLASSES

RATE, WINDOW = 16_000, 16_000 * 8
FLOOR_INDEX = {"backchannel": 0, "barge_in": 1, "overlap_other": 2, "other": 2}
IGNORE = -100


def read_window(path: Path, start: float, end: float, channel: int | None = None) -> np.ndarray:
    """Float32 mono samples of [start, end] seconds from a WAV or FLAC file; times before 0 are silence."""
    with sf.SoundFile(str(path)) as f:
        if f.samplerate != RATE:
            raise ValueError(f"{path}: expected 16 kHz audio, got {f.samplerate} Hz")
        first = max(0, int(round(start * RATE)))
        count = max(0, int(round(end * RATE)) - first)
        f.seek(min(first, f.frames))
        frames = f.read(count, dtype="float32", always_2d=True)
    audio = frames[:, channel or 0]
    lead = max(0, int(round(-start * RATE)))
    return np.concatenate([np.zeros(lead, np.float32), audio]) if lead else audio


@lru_cache(maxsize=64)
def _parquet_index(path: str, pid: int):
    """Open file and row-group start rows, per process (DataLoader workers must not share file handles)."""
    import pyarrow.parquet as pq
    handle = pq.ParquetFile(path)
    sizes = [handle.metadata.row_group(i).num_rows for i in range(handle.num_row_groups)]
    return handle, np.concatenate([[0], np.cumsum(sizes)])


@lru_cache(maxsize=8)
def _row_group(path: str, pid: int, group: int):
    return _parquet_index(path, pid)[0].read_row_group(group, columns=["audio"]).column("audio")


def read_parquet_clip(path: Path, row: int) -> np.ndarray:
    """Float32 mono samples of one clip stored Hugging Face style (struct of encoded bytes) in a parquet file.

    Reads only the row group holding the clip, so shuffled access is cheap when files have small row groups
    (`prepare_smart_turn.py` writes 8 rows per group)."""
    pid = os.getpid()
    _, starts = _parquet_index(str(path), pid)
    group = int(np.searchsorted(starts, row, side="right") - 1)
    if not 0 <= row < starts[-1]:
        raise IndexError(f"{path}: row {row} out of range")
    data = _row_group(str(path), pid, group)[row - int(starts[group])].as_py()["bytes"]
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if rate != RATE:
        raise ValueError(f"{path} row {row}: expected 16 kHz audio, got {rate} Hz")
    return audio[:, 0]


def left_pad(audio: np.ndarray) -> np.ndarray:
    return audio[-WINDOW:] if len(audio) >= WINDOW else np.pad(audio, (WINDOW - len(audio), 0))


def clean(record: dict) -> bool:
    return not (record.get("event") == "pause" and (record.get("self_bc_like") or record.get("onset_in_overlap")))


def labels(record: dict) -> tuple[float, float, int]:
    """(end_of_turn, will_continue, floor class); NaN or IGNORE where a label does not apply. A binary label is
    true/false, or a probability between 0 and 1 when a teacher model answered it (`model.teach`)."""
    def binary(value):
        return math.nan if value is None else float(value)
    floor = FLOOR_INDEX.get(record.get("overlap_class") or "", IGNORE)
    return binary(record.get("end_of_turn")), binary(record.get("will_continue")), floor


class PauseDataset(Dataset):
    def __init__(self, manifest: str | Path, data_dir: str | Path,
                 augment: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None,
                 limit: int | None = None, seed: int = 0, clean_only: bool = True,
                 complete_corpora: tuple[str, ...] = ()):
        """complete_corpora: corpora whose end-of-turn label means "the sentence is complete" (Smart Turn's
        definition); their label trains the complete head instead of end_of_turn."""
        with open(manifest) as handle:
            self.records = [r for r in (json.loads(line) for line in handle if line.strip())
                            if not clean_only or clean(r)]
        if limit is not None:
            self.records = self.records[:limit]
        self.data_dir, self.augment, self.seed = Path(data_dir), augment, seed
        self.complete_corpora = tuple(complete_corpora)

    def __len__(self) -> int:
        return len(self.records)

    def source(self, record: dict) -> Path:
        for key in ("ihm_path", "ihm_source"):
            if record.get(key) and (self.data_dir / record[key]).exists():
                return self.data_dir / record[key]
        return self.data_dir / record["audio_path"]

    def audio(self, record: dict) -> np.ndarray:
        """The clip that ends at the decision point. `"line": "landline"` in a record plays it through a simulated
        phone line (validation sets that test phone audio)."""
        if record.get("audio_row") is not None:  # parquet clips (Smart Turn, eot-bench): from the start of the clip
            clip = read_parquet_clip(self.data_dir / record["audio_path"], int(record["audio_row"]))
            end = record.get("clip_end")  # eot-bench: cut at the decision point inside the turn
            clip = clip if end is None else clip[: int(round(end * RATE))]
        else:
            clip = read_window(self.source(record), record["audio_start"], record["audio_end"])
        return landline(clip) if record.get("line") == "landline" else clip

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        audio = self.audio(record)
        if self.augment is not None:
            audio = self.augment(audio, np.random.default_rng((self.seed, index, torch.initial_seed() % 2**31)))
        features = compute_whisper_log_mel_features(left_pad(audio), do_normalize=True).astype(np.float32)
        end_of_turn, will_continue, floor = labels(record)
        complete = math.nan
        if record.get("corpus") in getattr(self, "complete_corpora", ()):  # older pickled datasets lack the field
            complete, end_of_turn = end_of_turn, math.nan
        return {"input_features": torch.from_numpy(features), "end_of_turn": torch.tensor(end_of_turn),
                "will_continue": torch.tensor(will_continue), "floor": torch.tensor(floor), "complete": torch.tensor(complete),
                "id": record.get("id", str(index))}


__all__ = ["FLOOR_CLASSES", "IGNORE", "PauseDataset", "clean", "labels", "left_pad", "read_parquet_clip", "read_window"]
