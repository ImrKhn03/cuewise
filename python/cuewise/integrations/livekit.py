"""LiveKit Agents integration: a streaming turn detector (LiveKit 1.9 `_StreamingTurnDetector` protocol).

    from cuewise.integrations.livekit import CuewiseTurnDetector
    session = AgentSession(..., turn_handling={"turn_detection": CuewiseTurnDetector()})

LiveKit pushes every caller audio frame to the stream, asks for a prediction once the caller has been silent
briefly, and cancels it if they resume. It compares the returned end-of-turn probability with
`unlikely_threshold()`: below it, LiveKit waits longer before replying. Cuewise's `hold` (the caller will
continue) is therefore returned as probability 0.
"""
from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from livekit import rtc
from livekit.agents.voice.turn import TurnDetectionEvent

from ..policy import Policy
from ..runtime import MODEL_RATE, Cuewise, Session


class CuewiseTurnDetector:
    def __init__(self, *, model: str | os.PathLike = "smart-turn-v3.2", policy: Policy | str | os.PathLike | None = None,
                 cache_dir: str | os.PathLike | None = None, cuewise: Cuewise | None = None,
                 languages: tuple[str, ...] | None = ("en",), prediction_timeout: float = 1.0):
        self._cuewise = cuewise or Cuewise.load(model, policy=policy, cache_dir=cache_dir)
        self._languages = languages
        self._timeout = prediction_timeout

    @property
    def model(self) -> str:
        return self._cuewise.name

    @property
    def provider(self) -> str:
        return "cuewise"

    @property
    def cuewise(self) -> Cuewise:
        return self._cuewise

    def stream(self, *, conn_options=None) -> "CuewiseTurnStream":
        return CuewiseTurnStream(self)

    def supports(self, language: str | None) -> bool:
        if language is None or self._languages is None:
            return True
        return str(language).split("-")[0].lower() in self._languages


class CuewiseTurnStream:
    def __init__(self, detector: CuewiseTurnDetector):
        self._detector = detector
        self._session: Session | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cuewise")
        self._pending: asyncio.Future | None = None
        self._last_audio_at = time.time()

    @property
    def model(self) -> str:
        return self._detector.model

    @property
    def provider(self) -> str:
        return self._detector.provider

    @property
    def is_fallback(self) -> bool:
        return False

    @property
    def prediction_timeout(self) -> float:
        return self._detector._timeout

    async def unlikely_threshold(self, language) -> float | None:
        return self._detector.cuewise.policy.end_of_turn_threshold

    async def backchannel_threshold(self, language) -> float | None:
        return None  # no backchannel head in this model

    async def supports_language(self, language) -> bool:
        return self._detector.supports(language)

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._session is None:
            self._session = self._detector.cuewise.session(frame.sample_rate)
        pcm = np.frombuffer(frame.data, dtype=np.int16)
        if frame.num_channels > 1:
            pcm = pcm.reshape(-1, frame.num_channels)[:, 0]
        self._session.push_audio(pcm)
        self._last_audio_at = time.time()

    def predict(self, chat_ctx=None) -> asyncio.Future:
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._pending = future
        session, requested = self._session, time.time()
        if session is None:
            future.set_result(TurnDetectionEvent(type="eot_prediction", end_of_turn_probability=1.0,
                                                 last_speaking_time=requested))
            return future

        def run():
            return session.at_pause()

        def done(task: asyncio.Future) -> None:
            if future.done():
                return
            if task.cancelled() or task.exception() is not None:
                future.set_exception(task.exception() or asyncio.CancelledError())
                return
            cue = task.result()
            probability = 0.0 if cue.action == "hold" else (cue.end_of_turn or 0.0)
            future.set_result(TurnDetectionEvent(
                type="eot_prediction", end_of_turn_probability=probability, last_speaking_time=requested,
                detection_delay=time.time() - self._last_audio_at, inference_duration=cue.inference_ms / 1000))

        asyncio.ensure_future(loop.run_in_executor(self._executor, run)).add_done_callback(done)
        return future

    def cancel_inference(self, *, timed_out: bool = False) -> None:
        if self._pending is not None and not self._pending.done():
            self._pending.cancel()
        self._pending = None

    def flush(self, reason: str | None = None) -> None:
        self.cancel_inference()
        if self._session is not None:
            self._session.reset()

    def on_start_of_turn(self, started_at: float) -> None:
        pass

    def end_input(self) -> None:
        pass

    async def aclose(self) -> None:
        self.cancel_inference()
        self._executor.shutdown(wait=False, cancel_futures=True)


__all__ = ["CuewiseTurnDetector", "CuewiseTurnStream", "MODEL_RATE"]
