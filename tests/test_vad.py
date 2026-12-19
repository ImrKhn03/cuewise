from pathlib import Path
import numpy as np
import pytest

from cuewise import Cuewise, runtime, vad


class Fake:
    skills = ("voice_activity",)

    def __init__(self):
        self.p = .8

    def voice_activity(self, history):
        assert 0 < len(history) <= 40960
        return self.p


def test_activity_waits_for_consecutive_evidence_and_resets():
    model = Fake()
    a, b = vad.VoiceStream(model), vad.VoiceStream(model)
    pcm = bytes(1024)
    assert a.push(pcm)["event"] is None
    assert a.push(pcm)["event"] == "speech_start"
    assert not b.push(pcm)["speaking"]
    model.p = .4
    assert a.push(pcm)["speaking"]
    model.p = .1
    for i in range(2):
        assert a.push(pcm)["event"] is None
    end = a.push(pcm)
    assert (end["event"], end["at_ms"], end["silence_ms"]) == ("speech_end",192,96)
    for _ in range(60):
        assert a.push(pcm)["event"] is None
    assert len(a.history) == len(a.reference) == 40960
    a.reset()
    assert not a.history and not a.reference and a.push(pcm)["at_ms"] == 32


def test_activity_invalid_packet_leaves_history_untouched():
    stream = vad.VoiceStream(Fake())
    for x in (b"", b"x", bytes(2050), "hi"):
        with pytest.raises(ValueError):
            stream.push(x)
    with pytest.raises(ValueError):
        stream.push(bytes(512),bytes(508))
    assert stream.samples == 0
    with pytest.raises(ValueError,match="voice_activity"):
        vad.VoiceStream(type("Old",(),{"skills":()})())


def test_playback_correlation_requires_recent_match():
    rng = np.random.default_rng(2)
    x = rng.integers(-11000,11000,16000,dtype="<i2")
    mic = np.r_[np.zeros(731),x[:-731]*.2].astype("<i2")
    assert vad.playback_match(mic.tobytes(),x.tobytes())
    assert vad.playback_match(mic[:1024].tobytes(),x[:1024].tobytes())
    assert not vad.playback_match(mic.tobytes(),bytes(x.nbytes))
    assert not vad.playback_match(x.tobytes(),mic.tobytes())
    mic[-320:] += x[-320:]
    assert not vad.playback_match(mic.tobytes(),x.tobytes())


MODEL = Path("runs/full-v094/timed/cuewise-full.onnx")


@pytest.mark.skipif(not MODEL.exists(),reason="requires local activity export")
def test_local_activity_forward_matches_onnx_and_handles_silence():
    cw=Cuewise.load(MODEL)
    rng=np.random.default_rng(66)
    assert cw.voice_activity(bytes(1024)) == 0.
    with pytest.raises(ValueError):
        cw.voice_activity(np.array([np.nan]))
    for level in (.005,.1):
        x=rng.normal(0,level,32000).astype(np.float32)
        expected=cw.predict(x).voice_activity
        score=vad.probability(cw._vad_weights,runtime.features(x)[0,:,699:799])
        assert score==pytest.approx(expected,abs=1e-5)
        assert 0 <= cw.voice_activity(x) <= 1
