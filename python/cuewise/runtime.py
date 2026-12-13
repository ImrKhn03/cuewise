"""Load a Cuewise model and run it: a stateless `predict()` and a per-call `Session`."""
from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ._whisper_features import compute_whisper_log_mel_features
from .cue import Cue, decide, reply_after_ms
from .models import ModelSpec, resolve
from .policy import DEFAULT_END_OF_TURN_THRESHOLD, Policy

MODEL_RATE = 16_000
WINDOW_SECONDS = 8
WINDOW = MODEL_RATE * WINDOW_SECONDS
HEADS = ("end_of_turn", "will_continue", "barge_in", "backchannel", "echo", "request_stable")
SKILLS = ("phone_line", "noise", "speaking_rate", "sentence_complete")  # read when a model has them
LANGUAGES_KEY = "cuewise.languages"                # model metadata: the codes of the `language` output, in order
SLOPE_KEY = "cuewise.silence_slope"                # model metadata: the policy's silence_slope measured for this model
THRESHOLD_KEY = "cuewise.end_of_turn_threshold"    # model metadata: the end_of_turn_threshold measured with that slope
ONE_READ = "cuewise.one_read."                     # model metadata: the same two settings under this prefix, measured for
#                                                    a host that asks once at each pause and waits (see `Cuewise.load`)
AGENT_INPUT = "agent_features"                     # models with the echo skill also hear what the agent says
MAX_QUEUED = MODEL_RATE * 120                      # agent audio handed over ahead of its playing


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


def features(audio16k: np.ndarray) -> np.ndarray:
    """The model's input for the last 8 s of a stream: [1, 80, 800]."""
    return compute_whisper_log_mel_features(window(audio16k), do_normalize=True)[None, :, :].astype(np.float32)


class Cuewise:
    """A loaded model plus its decision policy. Thread-safe for `predict`; one `Session` per call."""

    def __init__(self, path: Path, spec: ModelSpec | None, policy: Policy, threads: int = 1, one_read: bool = False):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        inputs = [i.name for i in self._session.get_inputs()]
        self._input = inputs[0]
        self.hears_agent = AGENT_INPUT in inputs
        """The model also takes what the agent says, to tell the agent's echo from the caller."""
        outputs = self._outputs = [o.name for o in self._session.get_outputs()]
        # An unregistered single-output model is treated as an end-of-turn model (like Smart Turn).
        self.heads = spec.heads if spec else tuple(o for o in outputs if o in HEADS) or ("end_of_turn",)
        self._named = set(self.heads) <= set(outputs)
        self.skills = tuple(o for o in outputs if o in SKILLS)
        metadata = self._session.get_modelmeta().custom_metadata_map
        codes = metadata.get(LANGUAGES_KEY, "")
        self.languages = tuple(codes.split(",")) if codes and "language" in outputs else ()
        """The languages the model can name, when it has a language output."""
        self._silence: np.ndarray | None = None
        self.name = spec.name if spec else path.stem
        self.spec = spec
        own = {key: metadata.get(key) for key in (SLOPE_KEY, THRESHOLD_KEY)}
        once = {key: metadata.get(ONE_READ + key.removeprefix("cuewise.")) for key in own}
        if one_read and all(once.values()):  # the pair measured for asking once; a file without one keeps its only pair
            own = once
        if policy.silence_slope is None:  # not set by the host: the model's own, or none
            policy = replace(policy, silence_slope=float(own[SLOPE_KEY] or 0.0))
        if policy.end_of_turn_threshold is None:  # likewise: the threshold measured together with that slope
            policy = replace(policy, end_of_turn_threshold=float(own[THRESHOLD_KEY] or DEFAULT_END_OF_TURN_THRESHOLD))
        self.policy = policy

    @classmethod
    def load(cls, model: str | os.PathLike = "smart-turn-v3.2", *, policy: Policy | str | os.PathLike | None = None,
             cache_dir: str | os.PathLike | None = None, threads: int = 1, one_read: bool = False) -> "Cuewise":
        """`one_read`: the host asks once at each pause and then waits for `reply_after_ms` (as Pipecat does), instead
        of asking again as the pause goes on. Asking once, the silence has to do more of the deciding, so a model
        file can carry a second pair of reply settings measured that way; this picks it when the policy sets none."""
        path, spec = resolve(model, cache_dir)
        if policy is None:
            policy = Policy()
        elif not isinstance(policy, Policy):
            policy = Policy.from_toml(policy)
        return cls(path, spec, policy, threads, one_read)

    def _run(self, audio16k: np.ndarray, agent16k: np.ndarray | None) -> dict[str, np.ndarray]:
        feeds = {self._input: features(audio16k)}
        if self.hears_agent:
            if agent16k is not None and np.any(agent16k):
                feeds[AGENT_INPUT] = features(agent16k)
            else:  # an agent that says nothing
                if self._silence is None:
                    self._silence = features(np.zeros(0, dtype=np.float32))
                feeds[AGENT_INPUT] = self._silence
        outputs = self._session.run(None, feeds)
        return dict(zip(self._outputs if self._named else self.heads, outputs))

    def _read(self, values: dict[str, np.ndarray]) -> tuple[dict[str, float], dict]:
        """(the heads' probabilities, what the model's other outputs say about the caller's audio)."""
        probabilities = {head: float(np.asarray(values[head]).reshape(-1)[0]) for head in self.heads}
        about = {name: float(np.asarray(values[name]).reshape(-1)[0]) for name in self.skills}
        if self.languages:
            scores = np.asarray(values["language"]).reshape(-1)[: len(self.languages)]
            best = int(scores.argmax())
            about.update(language=self.languages[best], language_probability=float(scores[best]))
        return probabilities, about

    def probabilities(self, audio16k: np.ndarray, agent16k: np.ndarray | None = None) -> dict[str, float]:
        return self._read(self._run(audio16k, agent16k))[0]

    def predict(self, audio: bytes | np.ndarray, sample_rate: int = MODEL_RATE, *, agent_speaking: bool = False,
                agent_audio: bytes | np.ndarray | None = None, agent_sample_rate: int | None = None,
                silence_ms: float = 0.0) -> Cue:
        """One decision from a stretch of caller audio ending now (at a pause, or while the agent speaks).
        `agent_audio` is what the agent said over the same stretch, ending at the same moment; models without the
        echo skill do not use it. `silence_ms` is how long the caller has been silent by now, from the host's voice
        activity detector; with it, a policy with a `silence_slope` lets a long silence count towards replying."""
        if not silence_ms >= 0:
            raise ValueError(f"silence_ms must be 0 or more, got {silence_ms}")
        started = time.perf_counter()
        agent = None
        if agent_audio is not None and self.hears_agent:
            agent = resample(to_float(agent_audio), agent_sample_rate or sample_rate)
        probabilities, about = self._read(self._run(resample(to_float(audio), sample_rate), agent))
        return Cue(**probabilities, **about, action=decide(probabilities, self.policy, agent_speaking, silence_ms),
                   reply_after_ms=None if agent_speaking else reply_after_ms(probabilities, self.policy),
                   inference_ms=round((time.perf_counter() - started) * 1000, 2), model=self.name)

    def session(self, sample_rate: int = MODEL_RATE, *, agent_sample_rate: int | None = None, agent_delay_ms: int = 0) -> "Session":
        return Session(self, sample_rate, agent_sample_rate=agent_sample_rate, agent_delay_ms=agent_delay_ms)


class Session:
    """Per-call state: the last 8 s of the caller's audio, what the agent said over the same 8 s, and whether the
    agent is speaking.

    The caller's audio is the clock: every `push_audio` moves it on by the length of the chunk. The agent's audio
    (`push_agent_audio`) is laid on the same clock as it plays; audio handed over faster than it plays waits its
    turn. `agent_delay_ms` is how long the agent's audio takes to reach the caller's loudspeaker after it is handed
    over (network and playout buffers), when the host knows it; the model itself allows for a further 0.4 s."""

    def __init__(self, model: Cuewise, sample_rate: int = MODEL_RATE, *, agent_sample_rate: int | None = None,
                 agent_delay_ms: int = 0):
        if not 0 <= agent_delay_ms <= 2000:
            raise ValueError(f"agent_delay_ms must be between 0 and 2000, got {agent_delay_ms}")
        self.model, self.sample_rate = model, sample_rate
        self.agent_sample_rate = agent_sample_rate or sample_rate
        self._delay = agent_delay_ms * MODEL_RATE // 1000
        self._agent_speaking = False
        self.reset()

    def push_audio(self, audio: bytes | np.ndarray) -> None:
        chunk = resample(to_float(audio), self.sample_rate)
        self._audio = np.concatenate([self._audio, chunk])[-WINDOW:]
        playing, self._queued = self._queued[: len(chunk)], self._queued[len(chunk):]
        quiet = np.zeros(len(chunk) - len(playing), dtype=np.float32)
        self._agent = np.concatenate([self._agent, playing, quiet])[-(WINDOW + self._delay):]

    def push_agent_audio(self, audio: bytes | np.ndarray) -> None:
        """What the agent is saying to the caller: hand it over as it is sent."""
        chunk = resample(to_float(audio), self.agent_sample_rate)
        self._queued = np.concatenate([self._queued, chunk])[:MAX_QUEUED]

    def agent_speaking(self, speaking: bool) -> None:
        self._agent_speaking = speaking
        if not speaking:  # finished or cut off: what has not played by now never will
            self._queued = np.zeros(0, dtype=np.float32)

    def tick(self, silence_ms: float = 0.0) -> Cue:
        """A decision now, from what has been heard so far: at a pause in the caller's speech or, while the agent
        speaks, when the caller's microphone picks up sound. `silence_ms`: how long the caller has been silent."""
        agent = self._agent[: len(self._agent) - self._delay] if self._delay else self._agent
        return self.model.predict(self._audio, MODEL_RATE, agent_speaking=self._agent_speaking, agent_audio=agent,
                                  silence_ms=silence_ms)

    def at_pause(self, silence_ms: float = 0.0) -> Cue:
        """Call when the voice activity detector sees a pause, and again as the pause goes on. A `wait` or `hold`
        comes with `reply_after_ms`: reply when the silence has lasted that long, unless the caller speaks first."""
        return self.tick(silence_ms)

    def reset(self) -> None:
        self._audio = np.zeros(0, dtype=np.float32)
        self._agent = np.zeros(0, dtype=np.float32)   # what the agent played, on the caller's clock
        self._queued = np.zeros(0, dtype=np.float32)  # handed over, not yet played
