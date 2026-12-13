"""Clips as a speakerphone gives them: the other side's voice comes back through the caller's microphone.

The floor head (backchannel or interruption?) hears only the caller's microphone. On a speakerphone that
microphone also holds the agent's voice, so the head is fitted and checked on such clips too
(`model.headfit --echo-passes`). Telling an echo with no caller in it from a real interruption is the echo
skill's job (`model.echo`), which also hears what the agent said.
"""
from __future__ import annotations

import hashlib

import numpy as np

from prepare_derived import partner

from .data import PauseDataset, read_window
from .echo_data import QUIET, echo_of, gate, rms

FRAME = 320  # 20 ms


def with_echo(caller: np.ndarray, agent: np.ndarray, rng: np.random.Generator, under_db: tuple[float, float] = (6.0, 36.0)) -> np.ndarray:
    """The caller's microphone with the agent's voice coming back, 6 to 36 dB under the caller's loudest moment."""
    echo = echo_of(gate(agent), rng, 1.0)
    if not np.any(echo):
        return caller
    frames = caller[: len(caller) // FRAME * FRAME].reshape(-1, FRAME).astype(np.float64)
    loudest = float(np.sqrt(np.square(frames).mean(axis=1).max())) if len(frames) else 0.0
    level = max(loudest, QUIET) * 10 ** (-rng.uniform(*under_db) / 20)
    return (caller + echo * (level / max(rms(echo), 1e-9))).astype(np.float32)


class EchoedPauses(PauseDataset):
    """A set's clips with the other side's track mixed in as an echo. A clip without another side (a one-person
    clip, or a call whose second track is missing) is returned as it is. The echo of a clip depends only on the
    clip and the seed."""

    def audio(self, record: dict) -> np.ndarray:
        clip = super().audio(record)
        path = record.get("audio_path", "")
        if record.get("audio_row") is not None or ".ch" not in path or not (self.data_dir / partner(path)).exists():
            return clip
        agent = read_window(self.data_dir / partner(path), record["audio_start"], record["audio_end"])
        agent = np.pad(agent, (0, max(0, len(clip) - len(agent))))[: len(clip)]
        rng = np.random.default_rng((self.seed, int(hashlib.sha1(str(record.get("id", path)).encode()).hexdigest()[:8], 16)))
        return with_echo(clip, agent, rng)
