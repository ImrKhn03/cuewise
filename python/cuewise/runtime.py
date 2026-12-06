"""Load a Cuewise model and run it: a stateless `predict()` and a per-call `Session`."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ._whisper_features import compute_whisper_log_mel_features
from .cue import Cue, decide
from .models import ModelSpec, resolve
from .policy import Policy

MODEL_RATE = 16_000
WINDOW_SECONDS = 8
WINDOW = MODEL_RATE * WINDOW_SECONDS


def to_float(audio: bytes | np.ndarray) -> np.ndarray:
    """PCM16 bytes, int16 or float audio -> float32 in [-1, 1]."""
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
    array = np.asarray(audio)
    if array.dtype == np.int16:
        return array.astype(np.float32) / 32768.0
    return array.astype(np.float32, copy=False)


def resample(audio: np.ndarray, rate: int) -> np.ndarray:
    """Linear resampling to 16 kHz; enough for the model's 80-band log-mel input (telephone 8 kHz included)."""
    if rate == MODEL_RATE or len(audio) == 0:
        return audio
    count = int(round(len(audio) * MODEL_RATE / rate))
    positions = np.linspace(0, len(audio) - 1, count, dtype=np.float64)
    return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)


def window(audio: np.ndarray) -> np.ndarray:
    """The last 8 s, left-padded with silence."""
    if len(audio) >= WINDOW:
        return audio[-WINDOW:]
    return np.pad(audio, (WINDOW - len(audio), 0))


class Cuewise:
    """A loaded model plus its decision policy. Thread-safe for `predict`; one `Session` per call."""

    def __init__(self, path: Path, spec: ModelSpec | None, policy: Policy, threads: int = 1):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        outputs = [o.name for o in self._session.get_outputs()]
        known = {"end_of_turn", "will_continue", "barge_in", "backchannel", "echo", "request_stable"}
        # An unregistered single-output model is treated as an end-of-turn model (like Smart Turn).
        self.heads = spec.heads if spec else tuple(o for o in outputs if o in known) or ("end_of_turn",)
        self._named = set(self.heads) <= set(outputs)
        self.name = spec.name if spec else path.stem
        self.spec = spec
        self.policy = policy

    @classmethod
    def load(cls, model: str | os.PathLike = "smart-turn-v3.2", *, policy: Policy | str | os.PathLike | None = None,
             cache_dir: str | os.PathLike | None = None, threads: int = 1) -> "Cuewise":
        path, spec = resolve(model, cache_dir)
        if policy is None:
            policy = Policy()
        elif not isinstance(policy, Policy):
            policy = Policy.from_toml(policy)
        return cls(path, spec, policy, threads)

    def probabilities(self, audio16k: np.ndarray) -> dict[str, float]:
        features = compute_whisper_log_mel_features(window(audio16k), do_normalize=True)
        outputs = self._session.run(None, {self._input: features[None, :, :].astype(np.float32)})
        if self._named:
            names = [o.name for o in self._session.get_outputs()]
            values = dict(zip(names, outputs))
            return {head: float(np.asarray(values[head]).reshape(-1)[0]) for head in self.heads}
        return {head: float(np.asarray(value).reshape(-1)[0]) for head, value in zip(self.heads, outputs)}

    def predict(self, audio: bytes | np.ndarray, sample_rate: int = MODEL_RATE, *, agent_speaking: bool = False) -> Cue:
        """One decision from a stretch of caller audio ending at a pause."""
        started = time.perf_counter()
        probabilities = self.probabilities(resample(to_float(audio), sample_rate))
        return Cue(**probabilities, action=decide(probabilities, self.policy, agent_speaking),
                   inference_ms=round((time.perf_counter() - started) * 1000, 2), model=self.name)

    def session(self, sample_rate: int = MODEL_RATE) -> "Session":
        return Session(self, sample_rate)


class Session:
    """Per-call state: the last 8 s of caller audio and whether the agent is speaking."""

    def __init__(self, model: Cuewise, sample_rate: int = MODEL_RATE):
        self.model, self.sample_rate = model, sample_rate
        self._audio = np.zeros(0, dtype=np.float32)
        self._agent_speaking = False

    def push_audio(self, audio: bytes | np.ndarray) -> None:
        chunk = resample(to_float(audio), self.sample_rate)
        self._audio = np.concatenate([self._audio, chunk])[-WINDOW:]

    def agent_speaking(self, speaking: bool) -> None:
        self._agent_speaking = speaking

    def at_pause(self) -> Cue:
        return self.model.predict(self._audio, MODEL_RATE, agent_speaking=self._agent_speaking)

    def reset(self) -> None:
        self._audio = np.zeros(0, dtype=np.float32)
