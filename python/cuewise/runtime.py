"""Load a Cuewise model and run it: a stateless `predict()` and a per-call `Session`."""
from __future__ import annotations

import os
import time
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ._whisper_features import compute_whisper_log_mel_features
from .cue import Cue, decide, reply_after_ms
from .languages import shortlist, select
from .models import ModelSpec, resolve
from .policy import DEFAULT_END_OF_TURN_THRESHOLD, Policy

MODEL_RATE = 16_000
WINDOW_SECONDS = 8
WINDOW = MODEL_RATE * WINDOW_SECONDS
HEADS = ("end_of_turn", "will_continue", "barge_in", "backchannel", "echo", "request_stable")
SKILLS = ("phone_line", "noise", "speaking_rate", "sentence_complete", "voice_activity")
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
    if array.ndim != 1 or array.dtype.kind not in "iuf":
        raise ValueError("expected mono numeric audio")
    if array.dtype == np.int16:
        return array.astype(np.float32) / 32768.0
    result = array.astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("expected finite mono audio")
    return result


def resample(audio: np.ndarray, rate: int) -> np.ndarray:
    """Linear resampling to 16 kHz; enough for the model's 80-band log-mel input (telephone 8 kHz included)."""
    if not isinstance(rate, (int, np.integer)) or isinstance(rate, bool) or rate <= 0:
        raise ValueError("expected a positive integer sample rate")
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
    return compute_whisper_log_mel_features(window(audio16k), do_normalize=True)[None, :, :].astype(np.float32, copy=False)


class Cuewise:
    """A loaded model plus its decision policy. Thread-safe for `predict`; one `Session` per call."""

    def __init__(self, path: Path, spec: ModelSpec | None, policy: Policy, threads: int = 1,
                 one_read: bool = False, languages=None, turn_profile="general"):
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
        self._optional_echo = metadata.get("cuewise.optional_raw_echo") == "true"
        self._timed_overlap = metadata.get("cuewise.overlap_read_ms") == "500"
        self._intent_pcm = metadata.get("cuewise.intent_pcm") == "filtered_onset_v1"
        self._late_intent = metadata.get("cuewise.late_intent") == "filtered_800_v1"
        self._wave_echo = metadata.get("cuewise.wave_echo")
        self._shared_intent = metadata.get("cuewise.timed_intent") == "shared_v1"
        self.turn_profiles = (("general", "indic") if metadata.get("cuewise.turn_profile") == "indic_v1"
                              else ("general",))
        self.turn_profile = self._profile(turn_profile)
        self._room_weights = None
        if metadata.get("cuewise.live") == "room_v1":
            from ._streaming import weights
            self._room_weights = weights(path)
        if "voice_activity" in self.skills:
            from .vad import weights
            if metadata.get("cuewise.vad") != "mic_v1":
                raise ValueError("unsupported activity detector")
            self._vad_weights = weights(path)
        codes = metadata.get(LANGUAGES_KEY, "")
        self.languages = tuple(codes.split(",")) if codes and "language" in outputs else ()
        """The languages the model can name, when it has a language output."""
        if self.languages:
            shape = getattr(self._session.get_outputs()[outputs.index("language")], "shape", None)
            size = shape[-1] if shape else None
            if ((isinstance(size, int) and size != len(self.languages))
                    or len(set(self.languages)) != len(self.languages) or "" in self.languages):
                raise ValueError("language codes do not match the graph")
        self.language_list = shortlist(self.languages, languages)
        self._silence: np.ndarray | None = None
        self.name = spec.name if spec else path.stem
        self.spec = spec
        if policy.barge_in_threshold is None:
            recommended = metadata.get("cuewise.recommended_barge_in_threshold", policy.barge_threshold)
            policy = replace(policy, barge_in_threshold=float(recommended))
        own = {key: metadata.get(key) for key in (SLOPE_KEY, THRESHOLD_KEY)}
        once = {key: metadata.get(ONE_READ + key.removeprefix("cuewise.")) for key in own}
        if one_read and all(once.values()):  # the pair measured for asking once; a file without one keeps its only pair
            own = once
        if policy.silence_slope is None:  # not set by the host: the model's own, or none
            policy = replace(policy, silence_slope=float(own[SLOPE_KEY] or 0.0))
        if policy.end_of_turn_threshold is None:  # likewise: the threshold measured together with that slope
            policy = replace(policy, end_of_turn_threshold=float(own[THRESHOLD_KEY] or DEFAULT_END_OF_TURN_THRESHOLD))
        if policy.reply_timeout_ms is None:
            # One-read hosts (Pipecat) have their own stop timer, already accounted for in calibration.
            if one_read:
                policy = replace(policy, reply_timeout_ms=0)
            elif own[SLOPE_KEY] is not None:
                policy = replace(policy, reply_timeout_ms=1500)
        self.policy = policy

    @classmethod
    def load(cls, model: str | os.PathLike = "smart-turn-v3.2", *, policy: Policy | str | os.PathLike | None = None,
             cache_dir: str | os.PathLike | None = None, threads: int = 1, one_read: bool = False,
             languages: list[str] | tuple[str, ...] | None = None, turn_profile: str = "general") -> "Cuewise":
        """`one_read`: the host asks once at each pause and then waits for `reply_after_ms` (as Pipecat does), instead
        of asking again as the pause goes on. Asking once, the silence has to do more of the deciding, so a model
        file can carry a second pair of reply settings measured that way; this picks it when the policy sets none."""
        path, spec = resolve(model, cache_dir)
        if policy is None:
            policy = Policy()
        elif not isinstance(policy, Policy):
            policy = Policy.from_toml(policy)
        return cls(path, spec, policy, threads, one_read, languages, turn_profile)

    def _profile(self, name):
        if not isinstance(name, str) or name not in self.turn_profiles:
            raise ValueError(f"unsupported turn profile {name!r} for this model")
        return name

    def _run(self, audio16k: np.ndarray, agent16k: np.ndarray | None, *, raw_echo_when_silent=True,
             timed_overlap=False, late_overlap=False, live_history=None, turn_profile=None) -> dict[str, np.ndarray]:
        profile = self.turn_profile if turn_profile is None else self._profile(turn_profile)
        feeds = {self._input: features(audio16k)}
        if profile == "indic":
            feeds["indic_request"] = np.asarray(True)
        if self.hears_agent:
            if agent16k is not None and np.any(agent16k[-WINDOW:]):
                feeds[AGENT_INPUT] = features(agent16k)
                if self._wave_echo in ("alignment_v1", "alignment_v2"):
                    from ._echo import evidence
                    acoustic = evidence(audio16k, agent16k)
                    if self._wave_echo == "alignment_v2":
                        from ._echo_context import evidence as context
                        acoustic = np.concatenate([acoustic, context(audio16k, agent16k)])
                        feeds["wave_request"] = np.asarray(True)
                    feeds["echo_pcm_features"] = acoustic[None]
                if live_history is not None:
                    feeds["live_history"] = live_history
                    feeds["live_request"] = np.asarray(True)
                elif self._shared_intent and (timed_overlap or late_overlap):
                    feeds["intent_request"] = np.asarray(True)
                if timed_overlap and self._timed_overlap:
                    feeds["overlap_at_500ms"] = np.asarray(True)
                    if self._intent_pcm or self._shared_intent or live_history is not None:
                        from ._intent import residual
                        clean = residual(audio16k, agent16k)
                        key = "late_intent_pcm" if self._shared_intent or live_history is not None else "intent_pcm"
                        feeds[key] = np.pad(clean[-8000:], (8000, 0))[None].astype(np.float32, copy=False)
                elif late_overlap and self._late_intent:
                    from ._intent import residual
                    clean = residual(audio16k, agent16k)
                    feeds["overlap_at_800ms"] = np.asarray(True)
                    feeds["late_intent_pcm"] = np.pad(clean[-12800:], (3200, 0))[None].astype(np.float32, copy=False)
            else:  # an agent that says nothing
                if self._silence is None:
                    self._silence = features(np.zeros(0, dtype=np.float32))
                feeds[AGENT_INPUT] = self._silence
                if self._optional_echo and not raw_echo_when_silent:
                    feeds["raw_echo_when_silent"] = np.asarray(False)
        outputs = self._session.run(None, feeds)
        return dict(zip(self._outputs if self._named else self.heads, outputs))

    def _read(self, values: dict[str, np.ndarray], languages=None) -> tuple[dict[str, float], dict]:
        """(the heads' probabilities, what the model's other outputs say about the caller's audio)."""
        probabilities = {head: float(np.asarray(values[head]).reshape(-1)[0]) for head in self.heads}
        about = {name: float(np.asarray(values[name]).reshape(-1)[0]) for name in self.skills}
        if self.languages:
            scores = np.asarray(values["language"]).reshape(-1)
            if len(scores) != len(self.languages):
                raise ValueError("language vector length does not match the model's language codes")
            about.update(select(self.languages, scores, self.language_list if languages is None else languages))
        return probabilities, about

    def probabilities(self, audio16k: np.ndarray, agent16k: np.ndarray | None = None) -> dict[str, float]:
        return self._read(self._run(audio16k, agent16k))[0]

    def predict(self, audio: bytes | np.ndarray, sample_rate: int = MODEL_RATE, *, agent_speaking: bool = False,
                agent_audio: bytes | np.ndarray | None = None, agent_sample_rate: int | None = None,
                silence_ms: float = 0.0, raw_echo_when_silent: bool = True, overlap_ms: int | None = None,
                languages: list[str] | tuple[str, ...] | None = None, turn_profile: str | None = None) -> Cue:
        """One decision from a stretch of caller audio ending now (at a pause, or while the agent speaks).
        `agent_audio` is what the agent said over the same stretch, ending at the same moment; models without the
        echo skill do not use it. `silence_ms` is how long the caller has been silent by now, from the host's voice
        activity detector. Set raw_echo_when_silent=False to omit echo when playback is missing or silent.
        Models that support this flag avoid the unused reference calculations.
        For synchronized playback, overlap_ms is elapsed audio from the caller onset.
        An explicit 500 ms read selects the early weights when available. Models
        with the late transfer support a separate 800 ms read during playback.
        A language list narrows the reported winner. The original winner and
        the list's total probability remain visible. All other heads are unchanged.
        The optional indic turn profile changes the endpoint score independently
        of the language list. Use it only with a graph advertising that profile."""
        if overlap_ms is not None and (type(overlap_ms) is not int or overlap_ms < 0):
            raise ValueError("overlap_ms must be a non-negative integer")
        if (not isinstance(silence_ms, (float, int, np.floating, np.integer))
                or isinstance(silence_ms, bool) or not np.isfinite(silence_ms) or silence_ms < 0):
            raise ValueError(f"silence_ms must be 0 or more, got {silence_ms}")
        if type(agent_speaking) is not bool or type(raw_echo_when_silent) is not bool:
            raise ValueError("expected boolean playback flags")
        started = time.perf_counter()
        allowed = shortlist(self.languages, languages)
        agent = None
        if agent_audio is not None and self.hears_agent:
            agent = resample(to_float(agent_audio), sample_rate if agent_sample_rate is None else agent_sample_rate)
        probabilities, about = self._read(self._run(resample(to_float(audio), sample_rate), agent,
                                                    raw_echo_when_silent=raw_echo_when_silent,
                                                    timed_overlap=agent_speaking and overlap_ms == 500,
                                                    late_overlap=agent_speaking and overlap_ms == 800,
                                                    turn_profile=turn_profile), allowed)
        return self._decision(probabilities, about, agent, agent_speaking, silence_ms, raw_echo_when_silent, started)

    def _predict_live(self, pcm, reference, ms, history, languages=None, turn_profile=None):
        started = time.perf_counter()
        agent = to_float(reference)
        values = self._run(to_float(pcm), agent, timed_overlap=ms == 500, late_overlap=ms == 800,
                           live_history=history, turn_profile=turn_profile)
        probabilities, about = self._read(values, languages)
        return self._decision(probabilities, about, agent, True, 0., True, started)

    def _decision(self, probabilities, about, agent, agent_speaking, silence_ms, raw_echo_when_silent, started):
        if not raw_echo_when_silent and (agent is None or not np.any(agent[-WINDOW:])):
            probabilities.pop("echo", None)
        # Preserve the raw head for offline scoring. A silent or absent reference
        # gives the echo detector no evidence to veto a caller's interruption.
        decision = probabilities
        if (agent_speaking and self.hears_agent and "echo" in probabilities
                and (agent is None or not np.any(agent[-WINDOW:]))):
            decision = {k: v for k, v in probabilities.items() if k != "echo"}
        return Cue(**probabilities, **about, action=decide(decision, self.policy, agent_speaking, silence_ms),
                   reply_after_ms=None if agent_speaking else reply_after_ms(probabilities, self.policy),
                   inference_ms=round((time.perf_counter() - started) * 1000, 2), model=self.name)

    def voice_activity(self, audio: bytes | np.ndarray, sample_rate: int = MODEL_RATE) -> float:
        """Score recent microphone speech from a rolling buffer, independent of turn decisions."""
        from .vad import score
        return score(self, resample(to_float(audio), sample_rate))

    def vad(self, *, room_guard: bool = False):
        """Per-call 16 kHz PCM16 detector. The experimental room guard needs aligned playback."""
        from .vad import VoiceStream
        return VoiceStream(self, room_guard=room_guard)

    def live(self, *, reads=(500, 800), detector="adaptive", languages=None, turn_profile=None):
        """Return a per-call packet stream that estimates caller onsets and scores overlap."""
        from .live import LiveStream
        return LiveStream(self, reads=reads, detector=detector, languages=languages, turn_profile=turn_profile)

    def session(self, sample_rate: int = MODEL_RATE, *, agent_sample_rate: int | None = None, agent_delay_ms: int = 0,
                languages=None, turn_profile=None) -> "Session":
        return Session(self, sample_rate, agent_sample_rate=agent_sample_rate, agent_delay_ms=agent_delay_ms,
                       languages=languages, turn_profile=turn_profile)


class _AudioHistory:
    """Bounded stream buffer. Only a decision needs a contiguous, stable snapshot."""

    def __init__(self, capacity: int):
        self.samples = np.empty(capacity, dtype=np.float32)
        self.end = self.size = 0
        self.lock = threading.Lock()

    def append(self, chunk: np.ndarray) -> None:
        with self.lock:
            self._append(chunk)

    def _append(self, chunk: np.ndarray) -> None:
        capacity = len(self.samples)
        chunk = chunk[-capacity:]
        n = min(len(chunk), capacity - self.end)
        self.samples[self.end:self.end + n] = chunk[:n]
        if n < len(chunk):
            self.samples[:len(chunk) - n] = chunk[n:]
        self.end = (self.end + len(chunk)) % capacity
        self.size = min(capacity, self.size + len(chunk))

    def snapshot(self) -> np.ndarray:
        with self.lock:
            if self.size <= self.end:
                return self.samples[self.end - self.size:self.end].copy()
            return np.concatenate((self.samples[self.end - self.size:], self.samples[:self.end]))


class Session:
    """Per-call state: the last 8 s of the caller's audio, what the agent said over the same 8 s, and whether the
    agent is speaking.

    The caller's audio is the clock: every `push_audio` moves it on by the length of the chunk. The agent's audio
    (`push_agent_audio`) is laid on the same clock as it plays; audio handed over faster than it plays waits its
    turn. `agent_delay_ms` is how long the agent's audio takes to reach the caller's loudspeaker after it is handed
    over (network and playout buffers), when the host knows it; the model itself allows for a further 0.4 s."""

    def __init__(self, model: Cuewise, sample_rate: int = MODEL_RATE, *, agent_sample_rate: int | None = None,
                 agent_delay_ms: int = 0, languages=None, turn_profile=None):
        if not 0 <= agent_delay_ms <= 2000:
            raise ValueError(f"agent_delay_ms must be between 0 and 2000, got {agent_delay_ms}")
        self.model, self.sample_rate = model, sample_rate
        self.languages = shortlist(model.languages, languages) if languages is not None else None
        self.turn_profile = model._profile(turn_profile) if turn_profile is not None else None
        self.agent_sample_rate = sample_rate if agent_sample_rate is None else agent_sample_rate
        self._delay = agent_delay_ms * MODEL_RATE // 1000
        self._agent_speaking = False
        self.reset()

    def push_audio(self, audio: bytes | np.ndarray) -> None:
        chunk = resample(to_float(audio), self.sample_rate)
        self._caller_history.append(chunk)
        if not self.model.hears_agent:
            return
        playing, self._queued = self._queued[: len(chunk)], self._queued[len(chunk):]
        if len(playing):
            self._agent_history.append(playing)
        if len(playing) < len(chunk):
            self._agent_history.append(np.zeros(min(WINDOW + self._delay, len(chunk) - len(playing)), np.float32))

    @property
    def _audio(self) -> np.ndarray:
        return self._caller_history.snapshot()

    @property
    def _agent(self) -> np.ndarray:
        return self._agent_history.snapshot() if self._agent_history else np.empty(0, np.float32)

    def push_agent_audio(self, audio: bytes | np.ndarray) -> None:
        """What the agent is saying to the caller: hand it over as it is sent."""
        if not self.model.hears_agent:
            return
        chunk = resample(to_float(audio), self.agent_sample_rate)
        self._queued = np.concatenate([self._queued, chunk])[:MAX_QUEUED]

    def agent_speaking(self, speaking: bool) -> None:
        self._agent_speaking = speaking
        if not speaking:  # finished or cut off: what has not played by now never will
            self._queued = np.zeros(0, dtype=np.float32)

    def tick(self, silence_ms: float = 0.0, *, overlap_ms: int | None = None) -> Cue:
        """A decision now, from what has been heard so far: at a pause in the caller's speech or, while the agent
        speaks, when the caller's microphone picks up sound. `silence_ms`: how long the caller has been silent."""
        agent = self._agent if self.model.hears_agent else None
        if agent is not None and self._delay:
            agent = agent[:-self._delay]
        return self.model.predict(self._audio, MODEL_RATE, agent_speaking=self._agent_speaking, agent_audio=agent,
                                  silence_ms=silence_ms, overlap_ms=overlap_ms, languages=self.languages,
                                  turn_profile=self.turn_profile)

    def quick_pause(self, endpoint: Cuewise, silence_ms: float = 0.0) -> Cue:
        """Use a separate low-latency pause model on the same caller history.
        Keep tick() for echo and interruptions and at_pause() for all side outputs.
        """
        if self._agent_speaking:
            raise ValueError("use tick while the agent is speaking")
        if not {"end_of_turn", "will_continue"}.issubset(endpoint.heads):
            raise ValueError("expected both Cuewise pause outputs")
        return endpoint.predict(self._audio, MODEL_RATE, silence_ms=silence_ms)

    def at_pause(self, silence_ms: float = 0.0) -> Cue:
        """Call when the voice activity detector sees a pause, and again as the pause goes on. A `wait` or `hold`
        comes with `reply_after_ms`: reply when the silence has lasted that long, unless the caller speaks first."""
        return self.tick(silence_ms)

    def reset(self) -> None:
        self._caller_history = _AudioHistory(WINDOW)
        self._agent_history = _AudioHistory(WINDOW + self._delay) if self.model.hears_agent else None
        self._queued = np.zeros(0, dtype=np.float32)  # handed over, not yet played
