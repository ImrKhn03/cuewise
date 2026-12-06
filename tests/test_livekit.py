import asyncio
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("livekit.agents")
from livekit import rtc  # noqa: E402
from livekit.agents.voice.turn import _StreamingTurnDetector, _StreamingTurnDetectorStream  # noqa: E402

from cuewise import Cuewise, Policy  # noqa: E402
from cuewise.integrations.livekit import CuewiseTurnDetector  # noqa: E402

STAND_IN = Path(os.environ.get("CUEWISE_STAND_IN", Path.home() / ".cache" / "cuewise" / "smart-turn-v3.2.onnx"))
pytestmark = pytest.mark.skipif(not STAND_IN.exists(), reason="stand-in model not cached")


def frame(seconds: float, rate: int = 48000) -> rtc.AudioFrame:
    n = int(rate * seconds)
    pcm = (np.sin(np.arange(n) / rate * 2 * np.pi * 200) * 6000).astype(np.int16)
    return rtc.AudioFrame(data=pcm.tobytes(), sample_rate=rate, num_channels=1, samples_per_channel=n)


def test_detector_satisfies_livekits_streaming_protocols():
    detector = CuewiseTurnDetector(cuewise=Cuewise.load(STAND_IN))
    assert isinstance(detector, _StreamingTurnDetector)
    assert isinstance(detector.stream(), _StreamingTurnDetectorStream)


def test_stream_predicts_from_pushed_audio_and_honours_policy_and_cancellation():
    async def scenario():
        detector = CuewiseTurnDetector(cuewise=Cuewise.load(STAND_IN, policy=Policy(end_of_turn_threshold=0.42)))
        stream = detector.stream()
        assert await stream.supports_language("en-US") and not await stream.supports_language("fr")
        assert await stream.unlikely_threshold("en") == 0.42
        stream.push_audio(frame(1.0))
        event = await asyncio.wait_for(stream.predict(), 5)
        assert 0.0 <= event.end_of_turn_probability <= 1.0 and event.inference_duration > 0
        cancelled = stream.predict()
        stream.cancel_inference()
        assert cancelled.cancelled()
        await stream.aclose()

    asyncio.run(scenario())
