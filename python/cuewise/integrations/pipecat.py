"""Pipecat integration: a drop-in replacement for Smart Turn in the user aggregator.

    from cuewise.integrations.pipecat import CuewiseTurnAnalyzer
    params = LLMUserAggregatorParams(turn_analyzer=CuewiseTurnAnalyzer(), ...)

Pipecat's `BaseSmartTurn` collects the caller's audio, and calls `_predict_endpoint` when its VAD sees a pause.
Cuewise answers it. A `hold` (the caller will continue) is reported as an incomplete turn, so Pipecat keeps
listening. With a policy that counts silence (`silence_slope`), the turn then ends once the silence has lasted as
long as the score asks for, instead of only at Pipecat's own limit (`stop_secs`).

Pipecat asks once at each pause, so a Cuewise model file is loaded with the reply settings it carries for that
(`Cuewise.load(one_read=True)`). It asks when its voice activity detector reports "stopped speaking", which is
`VADParams.stop_secs` into the silence, and counts silence only from there on: `vad_stop_secs` is that head start
(Pipecat's default; pass your own if you changed the detector's), so the policy counts the caller's whole silence.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn
from pipecat.audio.vad.vad_analyzer import VAD_STOP_SECS

from ..policy import Policy
from ..runtime import Cuewise


class CuewiseTurnAnalyzer(BaseSmartTurn):
    def __init__(self, *, model: str | os.PathLike = "smart-turn-v3.2", policy: Policy | str | os.PathLike | None = None,
                 cache_dir: str | os.PathLike | None = None, cuewise: Cuewise | None = None,
                 vad_stop_secs: float = VAD_STOP_SECS, **kwargs):
        super().__init__(**kwargs)
        if not 0.0 <= vad_stop_secs <= 5.0:
            raise ValueError(f"vad_stop_secs must be between 0 and 5, got {vad_stop_secs}")
        self._cuewise = cuewise or Cuewise.load(model, policy=policy, cache_dir=cache_dir, one_read=True)
        self._heard_ms = vad_stop_secs * 1000

    @property
    def cuewise(self) -> Cuewise:
        return self._cuewise

    def append_audio(self, buffer: bytes, is_speech: bool):
        if is_speech:  # the caller speaks again: back to Pipecat's own limit on silence
            self._stop_ms = self._params.stop_secs * 1000
        return super().append_audio(buffer, is_speech)

    def _predict_endpoint(self, audio_array: np.ndarray) -> dict[str, Any]:
        counted = self._silence_ms               # Pipecat counts silence from its detector's "stopped speaking" on
        silence_ms = counted + self._heard_ms    # the caller's silence so far
        cue = self._cuewise.predict(audio_array, self.sample_rate or 16_000, silence_ms=silence_ms)
        if cue.reply_after_ms is not None:
            self._stop_ms = min(self._params.stop_secs * 1000, max(cue.reply_after_ms - self._heard_ms, counted))
        return {"prediction": 1 if cue.action == "end_turn" else 0, "probability": cue.end_of_turn or 0.0}
