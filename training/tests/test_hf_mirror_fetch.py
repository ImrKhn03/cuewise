"""Tests for the Hugging Face mirror writer (uses ffmpeg, no network)."""
import io
import wave

import numpy as np
import pytest

import audio_fetch as A
import hf_mirror_fetch as H


def wav_bytes(samples: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


@pytest.fixture
def writer(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DATA_DIR", tmp_path)
    monkeypatch.setattr(A, "free_bytes", lambda _p: 10**12)
    return H.AmiWriter({"M1": 1.0, "M2": 1.0})


def test_writes_lossless_flac_and_skips_unwanted(writer, tmp_path):
    x = (np.random.default_rng(0).standard_normal(32000) * 3000).astype(np.int16)
    writer.row("M1.Mix-Headset.wav", wav_bytes(x))
    writer.row("ZZ9.Mix-Headset.wav", wav_bytes(x))
    out = tmp_path / "ami" / "audio" / "M1.Mix-Headset.flac"
    assert out.exists() and np.array_equal(H.pcm(str(out)), x)
    assert writer.written == ["M1"] and writer.skipped == ["ZZ9"] and writer.short == []


def test_existing_file_is_compared_not_overwritten(writer, tmp_path):
    x = (np.arange(32000) % 200 - 100).astype(np.int16)
    writer.row("M2.Mix-Headset.wav", wav_bytes(x))
    writer.row("M2.Mix-Headset.wav", wav_bytes(x))
    y = x.copy()
    y[100] += 1
    writer.row("M2.Mix-Headset.wav", wav_bytes(y))
    assert writer.verified == ["M2"] and writer.mismatch == ["M2"]


def test_low_disk_stops_writes(writer, monkeypatch):
    monkeypatch.setattr(A, "free_bytes", lambda _p: A.DISK_RESERVE_BYTES - 1)
    with pytest.raises(A.DiskFull):
        writer.row("M1.Mix-Headset.wav", wav_bytes(np.zeros(16000, np.int16)))
