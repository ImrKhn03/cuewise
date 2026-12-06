import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pipecat")
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState  # noqa: E402

from cuewise import Cuewise, Policy  # noqa: E402
from cuewise.integrations.pipecat import CuewiseTurnAnalyzer  # noqa: E402

STAND_IN = Path(os.environ.get("CUEWISE_STAND_IN", Path.home() / ".cache" / "cuewise" / "smart-turn-v3.2.onnx"))
pytestmark = pytest.mark.skipif(not STAND_IN.exists(), reason="stand-in model not cached")


def frames(seconds: float, voiced: bool, rate: int = 16000):
    n = int(rate * seconds)
    signal = (np.sin(np.arange(n) / rate * 2 * np.pi * 180) * (6000 if voiced else 0)).astype(np.int16)
    for i in range(0, n, 320):
        yield signal[i:i + 320].tobytes()


def run(analyzer: CuewiseTurnAnalyzer):
    analyzer.set_sample_rate(16000)
    for chunk in frames(1.5, True):
        analyzer.append_audio(chunk, True)
    for chunk in frames(0.3, False):
        analyzer.append_audio(chunk, False)
    import asyncio
    return asyncio.run(analyzer.analyze_end_of_turn())


def test_pipecat_runs_cuewise_where_smart_turn_runs_and_follows_the_policy():
    always = CuewiseTurnAnalyzer(cuewise=Cuewise.load(STAND_IN, policy=Policy(end_of_turn_threshold=0.0)))
    state, metrics = run(always)
    assert state == EndOfTurnState.COMPLETE and metrics is not None and 0.0 <= metrics.probability <= 1.0

    never = CuewiseTurnAnalyzer(cuewise=Cuewise.load(STAND_IN, policy=Policy(end_of_turn_threshold=1.0)))
    state, _ = run(never)
    assert state == EndOfTurnState.INCOMPLETE
