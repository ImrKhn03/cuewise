"""Optional host transcript helpers. No network calls or transcript logging."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import numpy as np

from .cue import Cue
from .settings import Word


class DraftTracker:
    """One per caller. Drafts are speculative text only, never permission to speak or run tools."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._previous = ""
        self._draft = ""

    def update(self, transcript: str, cue: Cue, *, final: bool = False) -> Literal["start", "keep", "cancel", "use", "wait"]:
        text = " ".join(transcript.split())
        repeated = text == self._previous
        self._previous = text
        if self._draft and (text != self._draft or cue.action in ("hold", "interrupt", "ignore")):
            self._draft = ""
            return "cancel"
        if cue.action == "end_turn" and final:
            ready = bool(self._draft)
            self.reset()
            return "use" if ready else "wait"
        if self._draft:
            return "keep"
        if not text or cue.action != "wait" or not (repeated or final):
            return "wait"
        if cue.request_stable is not None:
            stable = cue.request_stable >= 0.8
        else:
            stable = (cue.sentence_complete or 0) >= 0.8 and cue.will_continue is not None and cue.will_continue < 0.3
        if stable:
            self._draft = text
            return "start"
        return "wait"


@dataclass(frozen=True)
class Mask:
    """Absolute seconds on the caller audio clock."""
    start: float
    end: float
    kind: Literal["mute", "bleep"] = "mute"

    def __post_init__(self):
        if not (0 <= self.start < self.end and math.isfinite(self.end)) or self.kind not in ("mute", "bleep"):
            raise ValueError("invalid mask")


def word_masks(words: Sequence[Word], *, sensitive: Iterable[int] = (), bleep: Iterable[str] = (),
               padding_ms: int = 50) -> list[Mask]:
    """Combine host-labelled PII indices, digit/email tokens and an optional profanity list.
    Host must supply spans for spoken numbers, names, addresses and other sensitive phrases.
    """
    if padding_ms < 0:
        raise ValueError("negative padding")
    indices = set(sensitive)
    if any(i < 0 or i >= len(words) for i in indices):
        raise ValueError("invalid sensitive word index")
    blocked = {word.casefold() for word in bleep}
    pad = padding_ms / 1000
    masks = []
    for i, word in enumerate(words):
        token = word.text.casefold().strip(".,!?;:")
        private = i in indices or "@" in token or any(c.isdigit() for c in token)
        if private or token in blocked:
            if not 0 <= word.start < word.end:
                raise ValueError("missing word timing")
            masks.append(Mask(max(0, word.start - pad), word.end + pad, "mute" if private else "bleep"))
    return masks


class RedactionStream:
    """PCM16 mono recording branch. Release only audio whose masks the host has finalized.
    Keep separate from live inference. Discard unreviewed audio on shutdown.
    """

    def __init__(self, sample_rate: int = 16000, max_buffer_s: int = 30):
        if sample_rate <= 0 or max_buffer_s <= 0:
            raise ValueError("positive sample rate and buffer length required")
        self.rate = sample_rate
        self.limit = sample_rate * max_buffer_s
        self._start = 0
        self._pending = bytearray()
        self._masks: list[Mask] = []

    def push(self, pcm: bytes) -> None:
        if len(pcm) % 2:
            raise ValueError("partial PCM16 sample")
        if len(self._pending) + len(pcm) > self.limit * 2:
            raise BufferError("review pending audio before sending more")
        self._pending.extend(pcm)

    def release(self, through_s: float, masks: Iterable[Mask]) -> bytes:
        end = math.floor(through_s * self.rate)
        count = end - self._start
        if count < 0 or 2 * count > len(self._pending):
            raise ValueError("review time outside buffered audio")
        new = list(masks)
        if any(math.floor(m.start * self.rate) < self._start for m in new):
            raise ValueError("late mask overlaps audio already released")
        current = self._masks + new
        audio = np.frombuffer(self._pending[:2 * count], dtype="<i2")
        for mask in sorted(current, key=lambda m: m.kind == "mute"):
            a = max(self._start, math.floor(mask.start * self.rate))
            b = min(end, math.ceil(mask.end * self.rate))
            if b <= a:
                continue
            audio[a - self._start:b - self._start] = (0 if mask.kind == "mute" else
                                                      4000 * np.sin(2 * np.pi * 1000 * np.arange(a, b) / self.rate))
        self._masks = [m for m in current if math.ceil(m.end * self.rate) > end]
        self._start = end
        del self._pending[:2 * count]
        return audio.tobytes()
