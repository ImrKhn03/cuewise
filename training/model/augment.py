"""Audio augmentation for phone-like conditions. Every transform keeps the decision point at the end of the window."""
from __future__ import annotations

import numpy as np

RATE = 16_000


def gain(audio: np.ndarray, rng: np.random.Generator, db: float = 6.0) -> np.ndarray:
    return audio * np.float32(10 ** (rng.uniform(-db, db) / 20))


def telephone(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """8 kHz narrowband channel with mu-law companding, then back to 16 kHz (what an 8 kHz caller sounds like)."""
    expanded = _mu_law(audio[::2])
    wide = np.interp(np.arange(len(audio)) / 2, np.arange(len(expanded)), expanded)
    return wide.astype(np.float32)


def _mu_law(narrow: np.ndarray) -> np.ndarray:
    """Mu-law companding to 8 bits and back."""
    mu = 255.0
    companded = np.sign(narrow) * np.log1p(mu * np.minimum(np.abs(narrow), 1.0)) / np.log1p(mu)
    quantized = np.round(companded * 127) / 127
    return np.sign(quantized) * ((1 + mu) ** np.abs(quantized) - 1) / mu


def _a_law(narrow: np.ndarray) -> np.ndarray:
    """A-law companding to 8 bits and back (the European counterpart of mu-law)."""
    a, level = 87.6, np.minimum(np.abs(narrow), 1.0)
    scale = 1 + np.log(a)
    companded = np.where(level < 1 / a, a * level / scale, (1 + np.log(np.maximum(a * level, 1e-12))) / scale)
    quantized = np.round(companded * 127) / 127
    expanded = np.where(quantized < 1 / scale, quantized * scale / a, np.exp(quantized * scale - 1) / a)
    return np.sign(narrow) * expanded


def _to_line(audio: np.ndarray, low: float, high: float, slope: float = 0.0) -> np.ndarray:
    """The same signal at 8 kHz, keeping low..high Hz. `slope` is the width in Hz of the roll-off outside each
    edge (0 = a sharp cut). The length of `audio` must be even."""
    n = len(audio)
    spectrum = np.fft.rfft(audio)
    hz = np.fft.rfftfreq(n, 1 / RATE)
    if slope:
        spectrum *= np.clip((hz - low) / slope + 1, 0, 1) * np.clip((high - hz) / slope + 1, 0, 1)
    else:
        spectrum[(hz < low) | (hz > high)] = 0
    return np.fft.irfft(spectrum[: n // 4 + 1], n // 2) / 2


def _from_line(narrow: np.ndarray, n: int) -> np.ndarray:
    """An 8 kHz signal back at 16 kHz with `n` samples; nothing above 4 kHz."""
    return np.fft.irfft(np.fft.rfft(narrow), n) * 2


def landline(audio: np.ndarray) -> np.ndarray:
    """A simulated landline for validation sets: 300-3400 Hz at 8 kHz, mu-law, back to 16 kHz. Unlike `telephone`
    it filters before halving the rate and uses no randomness, so every model hears exactly the same line."""
    n = len(audio) - len(audio) % 2
    if n < 4:
        return audio.astype(np.float32)
    wide = _from_line(_mu_law(_to_line(audio[:n], 300, 3400)), n)
    return np.pad(wide, (0, len(audio) - n)).astype(np.float32)


def phone_line(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random phone line for training. The band edges, the companding, the line noise, the coding noise and the
    lost packets all vary, so a model trained on it learns phone lines in general and not one line."""
    n = len(audio) - len(audio) % 2
    if n < 640:
        return audio.astype(np.float32)
    narrow = _to_line(audio[:n], rng.uniform(150, 400), rng.uniform(3000, 3700), rng.uniform(50, 300))
    if rng.random() < 0.4:
        narrow = noise(narrow, rng, (15.0, 35.0))
    kind = rng.random()
    narrow = _mu_law(narrow) if kind < 0.6 else _a_law(narrow) if kind < 0.9 else narrow
    frames = narrow[: len(narrow) // 160 * 160].reshape(-1, 160)  # 20 ms at 8 kHz; a view into `narrow`
    if rng.random() < 0.5:  # a low-bitrate codec: noise that follows the loudness of each 20 ms of speech
        loudness = np.sqrt((frames ** 2).mean(axis=1, keepdims=True))
        frames += rng.standard_normal(frames.shape) * loudness * 10 ** (-rng.uniform(12, 30) / 20)
    if rng.random() < 0.3:  # lost packets play as silence
        frames[rng.random(len(frames)) < rng.uniform(0.005, 0.05)] = 0
    return np.pad(_from_line(narrow, n), (0, len(audio) - n)).astype(np.float32)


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


def phone_augment(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every clip goes through a random phone line: trains a phone-line specialist for `model.merge`."""
    if rng.random() < 0.3:
        audio = short_context(audio, rng)
    audio = gain(phone_line(audio, rng), rng)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


AUGMENTS = {"default": default_augment, "phone": phone_augment}
