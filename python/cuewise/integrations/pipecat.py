"""Pipecat integration: a drop-in replacement for Smart Turn in the user aggregator.

    from cuewise.integrations.pipecat import CuewiseTurnAnalyzer
    params = LLMUserAggregatorParams(turn_analyzer=CuewiseTurnAnalyzer(), ...)

Pipecat's `BaseSmartTurn` collects the caller's audio, and calls `_predict_endpoint` when its VAD sees a pause.
Cuewise answers it. A `hold` (the caller will continue) is reported as an incomplete turn, so Pipecat keeps
listening.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn

from ..policy import Policy
from ..runtime import Cuewise


class CuewiseTurnAnalyzer(BaseSmartTurn):
    def __init__(self, *, model: str | os.PathLike = "smart-turn-v3.2", policy: Policy | str | os.PathLike | None = None,
                 cache_dir: str | os.PathLike | None = None, cuewise: Cuewise | None = None, **kwargs):
        super().__init__(**kwargs)
        self._cuewise = cuewise or Cuewise.load(model, policy=policy, cache_dir=cache_dir)

    @property
    def cuewise(self) -> Cuewise:
        return self._cuewise

    def _predict_endpoint(self, audio_array: np.ndarray) -> dict[str, Any]:
        cue = self._cuewise.predict(audio_array, self.sample_rate or 16_000)
        return {"prediction": 1 if cue.action == "end_turn" else 0, "probability": cue.end_of_turn or 0.0}
