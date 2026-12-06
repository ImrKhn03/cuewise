"""Audio augmentation for phone-like conditions. Every transform keeps the decision point at the end of the window."""
from __future__ import annotations

import numpy as np

RATE = 16_000


def gain(audio: np.ndarray, rng: np.random.Generator, db: float = 6.0) -> np.ndarray:
    return audio * np.float32(10 ** (rng.uniform(-db, db) / 20))


def telephone(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """8 kHz narrowband channel with mu-law companding, then back to 16 kHz (what an 8 kHz caller sounds like)."""
    narrow = audio[::2]
    mu = 255.0
    companded = np.sign(narrow) * np.log1p(mu * np.minimum(np.abs(narrow), 1.0)) / np.log1p(mu)
    quantized = np.round(companded * 127) / 127
    expanded = np.sign(quantized) * ((1 + mu) ** np.abs(quantized) - 1) / mu
    wide = np.interp(np.arange(len(audio)) / 2, np.arange(len(expanded)), expanded)
    return wide.astype(np.float32)


def noise(audio: np.ndarray, rng: np.random.Generator, snr_db: tuple[float, float] = (10.0, 30.0)) -> np.ndarray:
    power = float(np.mean(audio ** 2)) or 1e-8
    target = power / 10 ** (rng.uniform(*snr_db) / 10)
    brown = np.cumsum(rng.standard_normal(len(audio))).astype(np.float32)
    brown -= np.linspace(brown[0], brown[-1], len(brown), dtype=np.float32)  # remove drift
    mix = 0.5 * rng.standard_normal(len(audio)).astype(np.float32) + 0.5 * brown / (np.std(brown) + 1e-8)
    return (audio + mix * np.sqrt(target / (np.mean(mix ** 2) + 1e-12))).astype(np.float32)


def short_context(audio: np.ndarray, rng: np.random.Generator, seconds: tuple[float, float] = (1.5, 8.0)) -> np.ndarray:
    """Keep only the last few seconds, as at the start of a call or a short turn."""
    keep = int(rng.uniform(*seconds) * RATE)
    return audio[-keep:] if keep < len(audio) else audio


def default_augment(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.3:
        audio = short_context(audio, rng)
    if rng.random() < 0.35:
        audio = telephone(audio, rng)
    if rng.random() < 0.35:
        audio = noise(audio, rng)
    audio = gain(audio, rng)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)
