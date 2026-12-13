"""Speech through real codecs (ffmpeg), for skills that must tell a phone line from full-band audio.

`narrow_codec` is what a phone line does to speech: 8 kHz sampling and a telephone codec (G.711 mu-law or A-law,
G.726 at 16 to 40 kbit/s). `wide_codec` is what a browser or app call does: Opus at 16 kHz, which adds coding
noise but keeps the band above 4 kHz. A phone-line detector fitted on both learns the narrow band, not "this audio
was coded". G.723.1 and narrowband Opus are not used here: `prepare_derived.py phone` keeps them for check sets
that no fitting ever saw.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
NARROW = {  # name: (sampling rate, encoder arguments, file suffix)
    "mulaw": (8000, ["-c:a", "pcm_mulaw"], ".wav"),
    "alaw": (8000, ["-c:a", "pcm_alaw"], ".wav"),
    "g726_16": (8000, ["-c:a", "g726", "-b:a", "16k"], ".wav"),
    "g726_24": (8000, ["-c:a", "g726", "-b:a", "24k"], ".wav"),
    "g726_32": (8000, ["-c:a", "g726", "-b:a", "32k"], ".wav"),
    "g726_40": (8000, ["-c:a", "g726", "-b:a", "40k"], ".wav"),
}
WIDE = {
    "opus16_16": (16000, ["-c:a", "libopus", "-b:a", "16k", "-application", "voip"], ".ogg"),
    "opus16_24": (16000, ["-c:a", "libopus", "-b:a", "24k", "-application", "voip"], ".ogg"),
    "opus16_32": (16000, ["-c:a", "libopus", "-b:a", "32k", "-application", "voip"], ".ogg"),
}


def through(audio: np.ndarray, codec: tuple[int, list[str], str]) -> np.ndarray:
    """16 kHz audio encoded with `codec`, decoded, back at 16 kHz and the same length (the few milliseconds a codec
    delays the signal are left in: a detector reads the whole clip)."""
    rate, encoder, suffix = codec
    with tempfile.TemporaryDirectory() as tmp:
        source, coded = Path(tmp) / "in.wav", Path(tmp) / f"coded{suffix}"
        sf.write(source, audio, RATE, subtype="PCM_16")
        quiet = ["ffmpeg", "-v", "error", "-y"]
        subprocess.run([*quiet, "-i", str(source), "-ar", str(rate), "-ac", "1", *encoder, str(coded)], check=True)
        decoded = subprocess.run([*quiet, "-i", str(coded), "-ar", str(RATE), "-ac", "1", "-f", "f32le", "pipe:1"],
                                 check=True, capture_output=True).stdout
    out = np.frombuffer(decoded, np.float32)
    return np.pad(out, (0, max(0, len(audio) - len(out))))[: len(audio)].astype(np.float32)


def _pick(table: dict, rng: np.random.Generator) -> tuple[int, list[str], str]:
    return table[sorted(table)[int(rng.integers(len(table)))]]


def narrow_codec(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return through(audio, _pick(NARROW, rng))


def wide_codec(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return through(audio, _pick(WIDE, rng))
