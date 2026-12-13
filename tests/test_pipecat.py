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


def test_with_a_silence_slope_the_turn_ends_when_the_silence_has_lasted_long_enough():
    def ends_within(analyzer: CuewiseTurnAnalyzer, more_silence_s: float) -> bool:
        state, _ = run(analyzer)                         # 0.3 s into the silence, the score alone is never enough
        states = [state] + [analyzer.append_audio(chunk, False) for chunk in frames(more_silence_s, False)]
        return EndOfTurnState.COMPLETE in states

    never = Policy(end_of_turn_threshold=1.0)
    assert not ends_within(CuewiseTurnAnalyzer(cuewise=Cuewise.load(STAND_IN, policy=never)), 0.4)
    sloped = CuewiseTurnAnalyzer(cuewise=Cuewise.load(STAND_IN, policy=Policy(end_of_turn_threshold=1.0, silence_slope=50.0)))
    assert ends_within(sloped, 0.4)                      # whatever the score: at most 553 ms of silence
    sloped.append_audio(next(frames(0.02, True)), True)
    assert sloped._stop_ms == 3000                       # the caller speaks again: Pipecat's own limit is back


def test_vad_stop_secs_counts_the_silence_the_detector_had_already_heard():
    """Pipecat asks at its detector's "stopped speaking", which comes `stop_secs` into the silence, and counts silence
    only from there. With `vad_stop_secs` the policy is given the caller's whole silence, so a reply that waits on
    the silence comes that much sooner."""
    slow = Policy(end_of_turn_threshold=1.0, silence_slope=10.0)           # a wait of well over a second
    plain = CuewiseTurnAnalyzer(cuewise=Cuewise.load(STAND_IN, policy=slow), vad_stop_secs=0.0)
    counted = CuewiseTurnAnalyzer(cuewise=Cuewise.load(STAND_IN, policy=slow))          # Pipecat's default detector: 0.2 s
    run(plain), run(counted)
    assert 300 < counted._stop_ms < 3000 and plain._stop_ms - counted._stop_ms == pytest.approx(200)
    with pytest.raises(ValueError):
        CuewiseTurnAnalyzer(cuewise=plain.cuewise, vad_stop_secs=-1)
