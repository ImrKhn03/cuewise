import shutil

import numpy as np
import pytest

from model.codecs import NARROW, RATE, WIDE, narrow_codec, through, wide_codec

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def speech_like(seconds=2.0, seed=0):
    """Noise shaped like speech energy: strong below 4 kHz and some above it."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    tones = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((300, 0.2), (1200, 0.15), (2500, 0.1), (5500, 0.08), (6800, 0.05)))
    return (tones + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def above_4k(audio):
    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    return float(spectrum[np.fft.rfftfreq(len(audio), 1 / RATE) > 4300].sum() / spectrum.sum())


def test_every_codec_returns_the_clip_at_its_length_and_a_phone_codec_removes_what_is_above_4_khz():
    audio = speech_like()
    assert above_4k(audio) > 0.05
    for name, codec in {**NARROW, **WIDE}.items():
        out = through(audio, codec)
        assert out.shape == audio.shape and out.dtype == np.float32, name
        assert float(np.abs(out).max()) > 0.05, name                      # still the signal, not silence
        if name in NARROW:
            assert above_4k(out) < 0.005, name
        else:
            assert above_4k(out) > 0.02, name                             # a wideband call keeps the upper band


def test_the_random_codecs_vary_and_are_repeatable():
    audio = speech_like(1.0)
    a, b = narrow_codec(audio, np.random.default_rng(1)), narrow_codec(audio, np.random.default_rng(1))
    assert np.array_equal(a, b)
    outs = {narrow_codec(audio, np.random.default_rng(seed)).tobytes() for seed in range(8)}
    assert len(outs) > 1
    assert above_4k(wide_codec(audio, np.random.default_rng(0))) > 0.02
