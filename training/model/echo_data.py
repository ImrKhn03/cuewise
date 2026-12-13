"""Clips for the echo skill: a caller's microphone with the agent's own voice coming back through it.

On a speakerphone the agent's voice leaves the caller's loudspeaker, crosses the room and enters the caller's
microphone a little later. Nothing on disk holds such recordings, so the echo is made here from the two sides of
real two-person calls (`prepare_derived.py echo`): the other side's track stands in for the agent, and
`echo_of` plays it late, through a small loudspeaker and a room, into the caller's track.

Every clip is a pair: what the caller's microphone holds and what the agent said (the reference). The label is 1
when the only thing to hear in the last second of the microphone is the agent's voice coming back, else 0:

    agent_alone   the agent talks, the caller is silent      with an echo: 1; without: 0 (there is nothing to hear)
    double_talk   the caller speaks over the agent           0, with or without an echo under the caller's voice
    caller_alone  the caller talks                           0

The reference is gated: an agent's speech is synthetic and digitally silent between phrases, a person's track is
not. When the other side is not talking at all the reference is silence, as it is for an agent that says nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cuewise._whisper_features import compute_whisper_log_mel_features

from .augment import noise, phone_line
from .data import left_pad, read_window

RATE = 16_000
HEARD = 300            # frames (3 s) of each side that the echo skill hears
NOW_S = 1.0            # the label is about the last second
KINDS = ("agent_alone", "double_talk", "caller_alone")
ECHO_SHARE = {"agent_alone": 0.85, "double_talk": 0.8, "caller_alone": 0.5}   # how often a clip of each kind gets an echo
QUIET = 1e-4           # a microphone with nothing in it still counts as this loud (digital silence has no level)
AUDIBLE_DB = 3.0       # an echo this far over what else is in the microphone can be heard


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-18)) if len(audio) else 0.0


def gate(audio: np.ndarray, below_db: float = 35.0, frame: int = 320, hang: int = 3) -> np.ndarray:
    """Silence every 20 ms frame more than `below_db` under the loudest one (frames next to speech are kept)."""
    n = len(audio) // frame
    if n == 0:
        return audio.astype(np.float32)
    level = 10 * np.log10(np.mean(np.square(audio[: n * frame].reshape(n, frame), dtype=np.float64), axis=1) + 1e-12)
    loud = level > level.max() - below_db
    keep = loud.copy()
    for shift in range(1, hang + 1):
        keep[shift:] |= loud[:-shift]
        keep[:-shift] |= loud[shift:]
    out = audio.astype(np.float32).copy()
    out[: n * frame][~np.repeat(keep, frame)] = 0.0
    return out


def convolve(audio: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    size = 1 << (len(audio) + len(kernel) - 2).bit_length()
    return np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(kernel, size), size)[: len(audio)].astype(np.float32)


def band(audio: np.ndarray, low: float, high: float) -> np.ndarray:
    """A small loudspeaker: little below `low` Hz and little above `high` Hz."""
    f = np.fft.rfftfreq(len(audio), 1 / RATE)
    shape = 1 / np.sqrt(1 + (low / np.maximum(f, 1.0)) ** 4) / np.sqrt(1 + (f / high) ** 6)
    return np.fft.irfft(np.fft.rfft(audio) * shape, len(audio)).astype(np.float32)


def echo_of(agent: np.ndarray, rng: np.random.Generator, level: float) -> np.ndarray:
    """The agent's audio as the caller's microphone hears it: up to 0.35 s late, through a small loudspeaker (now
    and then driven into distortion) and a room. `level` is its loudness (RMS) over the last 3 s."""
    if len(agent) < 2 or not np.any(agent):
        return np.zeros(len(agent), np.float32)
    tail = int(rng.uniform(0.03, 0.4) * RATE)
    reverb = rng.standard_normal(tail) * np.exp(-6.9 * np.arange(tail) / tail)          # 60 dB down at its end
    room = np.concatenate([[1.0], rng.uniform(0.1, 0.7) * reverb / (np.sqrt(np.sum(reverb ** 2)) + 1e-9)])
    out = band(convolve(agent, room.astype(np.float32)), rng.uniform(100, 500), rng.uniform(3000, 7500))
    if rng.random() < 0.3:
        peak, drive = float(np.abs(out).max()) + 1e-9, rng.uniform(1.5, 4.0)
        out = np.tanh(drive * out / peak) * peak / np.tanh(drive)
    delay = int(rng.uniform(0.0, 0.35) * RATE)
    out = np.concatenate([np.zeros(delay, np.float32), out])[: len(agent)]
    return (out * min(level / max(rms(out[-3 * RATE:]), 1e-9), 1e4)).astype(np.float32)


def mix(caller: np.ndarray, agent: np.ndarray, kind: str, agent_active: bool, rng: np.random.Generator,
        rough: bool = True) -> tuple[np.ndarray, np.ndarray, float, float | None]:
    """(microphone, reference, label, how many dB the echo is over what else the microphone holds, None without an
    echo). `rough` also plays some microphones through a phone line or adds noise."""
    reference = gate(agent) if agent_active else np.zeros(len(agent), np.float32)
    microphone, label, over = caller.astype(np.float32).copy(), 0.0, None
    now = int(NOW_S * RATE)
    if agent_active and rng.random() < ECHO_SHARE[kind]:
        if kind == "agent_alone":   # over the room noise of a silent caller: from barely there to loud
            own, over = max(rms(caller[-now:]), QUIET), rng.uniform(5.0, 40.0)
        else:                       # under or level with the caller's own voice
            own, over = max(rms(caller[-3 * RATE:]), QUIET), rng.uniform(-30.0, 0.0)
        echo = echo_of(reference, rng, own * 10 ** (over / 20))
        microphone = microphone + echo
        if kind == "agent_alone":   # an agent that pauses for the last second leaves nothing to hear
            label = float(20 * np.log10(max(rms(echo[-now:]), 1e-12) / max(rms(caller[-now:]), QUIET)) >= AUDIBLE_DB)
    if rough and rng.random() < 0.3:
        microphone = phone_line(microphone, rng)
    if rough and rng.random() < 0.3:
        microphone = noise(microphone, rng, (15.0, 35.0))
    return microphone.astype(np.float32), reference, label, over


def heard(audio: np.ndarray) -> np.ndarray:
    """The last 3 s of the model's own features of a clip ([80, HEARD])."""
    return compute_whisper_log_mel_features(left_pad(audio), do_normalize=True)[:, -HEARD:].astype(np.float32)


class EchoDataset(Dataset):
    """Rows of manifests/echo. Training clips get a new echo every time they are read; check clips always the same."""

    def __init__(self, manifest: str | Path, data_dir: str | Path, train: bool, seed: int = 0, limit: int | None = None):
        with open(manifest) as handle:
            self.records = [json.loads(line) for line in handle if line.strip()]
        if limit is not None:
            self.records = self.records[:: max(1, len(self.records) // limit)][:limit]
        self.data_dir, self.train, self.seed = Path(data_dir), train, seed

    def __len__(self) -> int:
        return len(self.records)

    def sides(self, record: dict) -> tuple[np.ndarray, np.ndarray]:
        caller = read_window(self.data_dir / record["audio_path"], record["audio_start"], record["audio_end"])
        agent = read_window(self.data_dir / record["agent_path"], record["audio_start"], record["audio_end"])
        return caller, np.pad(agent, (0, max(0, len(caller) - len(agent))))[: len(caller)]

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        rng = np.random.default_rng((self.seed, index, torch.initial_seed() % 2**31) if self.train else (self.seed, index))
        caller, agent = self.sides(record)
        microphone, reference, label, over = mix(caller, agent, record["kind"], bool(record.get("agent_active", True)), rng)
        return {"caller": torch.from_numpy(heard(microphone)), "agent": torch.from_numpy(heard(reference)),
                "label": torch.tensor(label), "kind": torch.tensor(KINDS.index(record["kind"])),
                "over_db": torch.tensor(float("nan") if over is None else float(over))}
