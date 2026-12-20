"""Provider setting hints (rule-based in v0; learned in later versions).

Ranges follow the literature review: speaking rate stays within about 0.85-1.15 of the voice's default (larger
changes read as unnatural or patronizing), pitch is never changed, and STT end-of-turn silence is lengthened
only when the caller is expected to say something long and structured (digits, an address).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

AnswerType = Literal["free", "yes_no", "digits", "date", "name", "address", "email"]
TYPICAL_WORDS_PER_MINUTE = 160.0
TYPICAL_SYLLABLES_PER_SECOND = 3.67  # median label of the speaking-rate head's validation clips (1,643, Open Yap)


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class SuggestedSettings:
    tts_speed: float
    """Multiplier on the voice's default speaking rate."""
    stt_end_of_turn_ms: int
    """Silence after speech before the turn may end."""
    keyword_hints: tuple[str, ...] = ()


def speaking_rate(words: Sequence[Word]) -> float | None:
    """Caller words per minute over their recent speech, from STT word timings."""
    timed = [w for w in words if w.end > w.start]
    if len(timed) < 6:
        return None
    seconds = timed[-1].end - timed[0].start
    return len(timed) / seconds * 60 if seconds > 0 else None


def pace_speed(rate: float | None, typical: float = TYPICAL_SYLLABLES_PER_SECOND) -> float:
    """The voice speed that follows a caller's rate (a model's `speaking_rate` by default), within 0.85-1.15."""
    if rate is None:
        return 1.0
    return round(min(1.15, max(0.85, 1.0 + (rate / typical - 1.0) * 0.5)), 2)


def suggested_settings(words: Sequence[Word] = (), next_answer: AnswerType = "free",
                       base_end_of_turn_ms: int = 350) -> SuggestedSettings:
    end_of_turn = {"digits": 2.0, "address": 2.0, "email": 2.0, "date": 1.5, "name": 1.5}.get(next_answer, 1.0)
    hints = {"digits": ("zero", "oh", "double"), "email": ("at", "dot", "underscore")}.get(next_answer, ())
    return SuggestedSettings(tts_speed=pace_speed(speaking_rate(words), TYPICAL_WORDS_PER_MINUTE),
                             stt_end_of_turn_ms=int(base_end_of_turn_ms * end_of_turn), keyword_hints=hints)
