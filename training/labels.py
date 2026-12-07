"""Turn-taking labels for Cuewise v0 (milestone M1).

Pure functions over word-level time alignments; no file or audio I/O, so every rule
here is unit-tested in ``tests/test_labels.py``.

Two kinds of decision point are labelled:

* **pause** - speaker S stops talking for at least ``MIN_PAUSE_S``. The decision point
  is the pause onset ``t0`` (end of S's last word). Labels:
    - ``end_of_turn``: S does not resume before another speaker takes the floor.
    - ``will_continue``: S resumes within ``WILL_CONTINUE_S`` of ``t0``.
* **overlap** - speaker B starts talking while another speaker S is mid-turn. The
  decision point is ``OVERLAP_DECISION_S`` after B's onset (a fixed horizon, so the
  window length never reveals the class). Label ``overlap_class``:
    - ``barge_in``: the floor changes - S stops while B is still talking and B goes on
      to hold the floor.
    - ``backchannel``: short (<= ``BC_MAX_DUR_S``) and no floor change.
    - ``overlap_other``: long overlap with no floor change (side talk, failed grabs).

Labels look into the future (they are targets); inputs must not. The audio and text
references built from these events end at the decision point.

"Taking the floor" means producing at least ``FLOOR_MIN_SPEECH_S`` of
non-backchannel speech. Backchannel-like talkspurts (short and made only of
backchannel tokens such as "yeah", "mm-hmm", "right") never take the floor.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Sequence

MIN_PAUSE_S = 0.100  # gaps shorter than this stay inside one talkspurt
WILL_CONTINUE_S = 1.0  # horizon for will_continue
CONTEXT_S = 8.0  # audio context before a decision point
BC_MAX_DUR_S = 1.0  # backchannels are at most this long
BC_MAX_WORDS = 4
FLOOR_MIN_SPEECH_S = 0.5  # non-backchannel speech needed to "take the floor"
FLOOR_WINDOW_S = 2.0  # overlap: look this far after the incumbent stops
INCUMBENT_MIN_S = 0.5  # overlap: incumbent must have been talking this long
OVERLAP_DECISION_S = 0.5  # overlap: decision point after the onset

OVERLAP_CLASSES = ("backchannel", "barge_in", "overlap_other")

# Single tokens that, on their own or in sequence, make a backchannel.
# Fillers "uh"/"um" are deliberately absent: alone they usually start a turn.
BACKCHANNEL_TOKENS = frozenset(
    {
        "yeah", "yes", "yep", "yup", "ya", "yah", "aye",
        "mm", "mmm", "mm-hmm", "mm-hm", "mhm", "mm-mm", "hmm", "hm", "hmm-mm",
        "uh-huh", "uh-hu", "um-hum", "uh-hum", "huh",
        "right", "okay", "ok", "alright", "sure", "fine",
        "oh", "ah", "aha", "ooh", "wow", "whoa",
        "cool", "nice", "great", "good", "true", "exactly", "really", "indeed",
        "absolutely", "definitely", "totally", "correct", "yeah-yeah",
    }
)
BACKCHANNEL_PHRASES = (
    ("i", "see"),
    ("of", "course"),
    ("all", "right"),
    ("that's", "right"),
    ("that's", "true"),
    ("got", "it"),
    ("i", "know"),
    ("fair", "enough"),
    ("makes", "sense"),
    ("sounds", "good"),
)

_STRIP = re.compile(r"^[^\w']+|[^\w']+$")


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Spurt:
    """A talkspurt: one speaker's words with internal gaps < ``MIN_PAUSE_S``."""

    speaker: str
    start: float
    end: float
    words: tuple[str, ...]

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def bc_like(self) -> bool:
        return (
            self.duration <= BC_MAX_DUR_S
            and len(self.words) <= BC_MAX_WORDS
            and is_backchannel_text(self.words)
        )


@dataclass(frozen=True)
class PauseEvent:
    speaker: str
    spurt_index: int
    t0: float  # pause onset = decision point
    next_onset: float | None  # S's next speech onset (None: never in session)
    end_of_turn: bool | None  # None: masked, uncertain annotation could flip it
    will_continue: bool | None
    floor_taker: str | None
    floor_time: float | None  # when floor_taker reached FLOOR_MIN_SPEECH_S
    self_bc_like: bool  # S's own spurt looks like a backchannel
    onset_in_overlap: bool  # S's spurt started while someone else held a turn

    @property
    def pause_s(self) -> float | None:
        return None if self.next_onset is None else self.next_onset - self.t0


@dataclass(frozen=True)
class OverlapEvent:
    speaker: str  # B, who starts talking in overlap
    incumbent: str  # S, who was mid-turn
    onset: float
    offset: float  # end of B's talkspurt
    incumbent_end: float  # end of S's talkspurt that B overlapped
    overlap_class: str
    lexical_bc: bool  # B's talkspurt matches the backchannel lexicon

    @property
    def decision_time(self) -> float:
        return self.onset + OVERLAP_DECISION_S


def normalize_token(token: str) -> str:
    t = token.strip().lower().replace("_", "")
    return _STRIP.sub("", t)


def is_backchannel_text(words: Sequence[str]) -> bool:
    toks = [t for t in (normalize_token(w) for w in words) if t]
    if not toks:
        return False
    i = 0
    while i < len(toks):
        for phrase in BACKCHANNEL_PHRASES:
            if tuple(toks[i : i + len(phrase)]) == phrase:
                i += len(phrase)
                break
        else:
            if toks[i] not in BACKCHANNEL_TOKENS:
                return False
            i += 1
    return True


def build_spurts(speaker: str, words: Iterable[Word], min_gap: float = MIN_PAUSE_S) -> list[Spurt]:
    """Merge one speaker's words into talkspurts (gaps < ``min_gap`` are bridged)."""
    ordered = sorted(words, key=lambda w: (w.start, w.end))
    spurts: list[Spurt] = []
    cur_start = cur_end = None
    cur_words: list[str] = []
    for w in ordered:
        if w.end < w.start:
            raise ValueError(f"word ends before it starts: {w}")
        if cur_end is not None and w.start - cur_end < min_gap:
            cur_end = max(cur_end, w.end)
            cur_words.append(w.text)
            continue
        if cur_end is not None:
            spurts.append(Spurt(speaker, cur_start, cur_end, tuple(cur_words)))
        cur_start, cur_end, cur_words = w.start, w.end, [w.text]
    if cur_end is not None:
        spurts.append(Spurt(speaker, cur_start, cur_end, tuple(cur_words)))
    return spurts


def _overlaps(intervals: Sequence[tuple[float, float]], a: float, b: float) -> bool:
    return any(s < b and e > a for s, e in intervals)


def _union(spans: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for lo, hi in sorted(x for x in spans if x[1] > x[0]):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


class _Timeline:
    """Per-speaker sorted talkspurts with fast range queries."""

    def __init__(self, spurts_by_speaker: Mapping[str, Sequence[Spurt]]):
        self.spurts = {k: sorted(v, key=lambda s: s.start) for k, v in spurts_by_speaker.items()}
        self.starts = {k: [s.start for s in v] for k, v in self.spurts.items()}
        # Longest spurt per speaker bounds how far back a range query must look.
        self.max_dur = {k: max((s.duration for s in v), default=0.0) for k, v in self.spurts.items()}

    def in_range(self, speaker: str, a: float, b: float) -> Iterator[Spurt]:
        """Spurts of ``speaker`` overlapping [a, b), in start order (lazy)."""
        starts, spurts = self.starts[speaker], self.spurts[speaker]
        i = bisect.bisect_left(starts, a - self.max_dur[speaker] - 1e-9)
        while i < len(spurts) and spurts[i].start < b:
            if spurts[i].end > a:
                yield spurts[i]
            i += 1

    def index_of(self, spurt: Spurt) -> int:
        return bisect.bisect_left(self.starts[spurt.speaker], spurt.start)

    def floor_time(
        self, speaker: str, a: float, b: float, extra: Sequence[tuple[float, float]] = ()
    ) -> float | None:
        """When ``speaker`` accumulates FLOOR_MIN_SPEECH_S of non-backchannel speech in [a, b).

        ``extra`` intervals (e.g. uncertain spans) are counted as speech too.
        """
        spans = [(max(s.start, a), min(s.end, b)) for s in self.in_range(speaker, a, b) if not s.bc_like]
        spans += [(max(x, a), min(y, b)) for x, y in extra if x < b and y > a]
        total = 0.0
        for lo, hi in _union(spans):
            if total + (hi - lo) >= FLOOR_MIN_SPEECH_S:
                return lo + (FLOOR_MIN_SPEECH_S - total)
            total += hi - lo
        return None

    def turn_holder_at(self, t: float, exclude: str) -> bool:
        """True if another speaker is inside a non-backchannel spurt at time t."""
        for spk in self.spurts:
            if spk == exclude:
                continue
            if any(not s.bc_like and s.start < t < s.end for s in self.in_range(spk, t, t + 1e-6)):
                return True
        return False


def label_pauses(
    spurts_by_speaker: Mapping[str, Sequence[Spurt]],
    session_end: float,
    uncertain: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    self_noise: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> tuple[list[PauseEvent], dict[str, int]]:
    """Label every pause >= MIN_PAUSE_S of every speaker.

    ``uncertain``: per-speaker intervals where activity is unknown (untimed words,
    untranscribable gaps, unexplained ASR insertions). Each label is computed under
    the two extreme readings of those intervals (all silence / all non-backchannel
    speech, choosing whichever pushes the label each way); if the readings disagree
    the label is ``None`` (masked), and the pause is dropped when both labels are.
    ``self_noise``: per-speaker non-speech vocal sounds (laughs, coughs). A pause is
    dropped if the speaker's own vocal sound fills its first MIN_PAUSE_S, because the
    audio is then not silent at the decision point.
    """
    uncertain = uncertain or {}
    self_noise = self_noise or {}
    tl = _Timeline(spurts_by_speaker)
    inf = float("inf")
    events: list[PauseEvent] = []
    dropped = {"uncertain": 0, "vocal_sound": 0}
    for spk, spurts in tl.spurts.items():
        own_unc = uncertain.get(spk, ())
        for i, sp in enumerate(spurts):
            t0 = sp.end
            t1 = spurts[i + 1].start if i + 1 < len(spurts) else inf
            if t1 == inf and session_end - t0 < MIN_PAUSE_S:
                continue  # speech runs to the end of the recording: no pause
            if _overlaps(self_noise.get(spk, ()), t0, t0 + MIN_PAUSE_S):
                dropped["vocal_sound"] += 1
                continue
            if _overlaps(own_unc, t0, t0 + MIN_PAUSE_S):
                dropped["uncertain"] += 1  # cannot tell that a pause happened at all
                continue
            # Earliest possible resumption if S's uncertain spans were speech.
            t1_early = min([t1] + [max(a, t0) for a, b in own_unc if b > t0 and a < t1])
            horizon = t1 if t1 != inf else session_end
            taker, f_obs, f_min = None, None, None
            for other in tl.spurts:
                if other == spk:
                    continue
                ft = tl.floor_time(other, t0, horizon)
                if ft is not None and (f_obs is None or ft < f_obs):
                    taker, f_obs = other, ft
                fm = tl.floor_time(other, t0, horizon, uncertain.get(other, ()))
                if fm is not None and (f_min is None or fm < f_min):
                    f_min = fm
            for other, iv in uncertain.items():  # uncertain-only speakers with no spurts
                if other != spk and other not in tl.spurts:
                    fm = _Timeline({other: []}).floor_time(other, t0, horizon, iv)
                    if fm is not None and (f_min is None or fm < f_min):
                        f_min = fm
            eot_most = t1 == inf or (f_min is not None and f_min < t1)
            eot_least = t1_early == inf or (f_obs is not None and f_obs < t1_early)
            wc_most = t1_early - t0 <= WILL_CONTINUE_S
            wc_least = t1 - t0 <= WILL_CONTINUE_S
            eot = eot_most if eot_most == eot_least else None
            wc = wc_most if wc_most == wc_least else None
            if eot is None and wc is None:
                dropped["uncertain"] += 1
                continue
            events.append(
                PauseEvent(
                    speaker=spk,
                    spurt_index=i,
                    t0=t0,
                    next_onset=None if t1 == inf else t1,
                    end_of_turn=eot,
                    will_continue=wc,
                    floor_taker=taker,
                    floor_time=f_obs,
                    self_bc_like=sp.bc_like,
                    onset_in_overlap=tl.turn_holder_at(sp.start, exclude=spk),
                )
            )
    events.sort(key=lambda e: (e.t0, e.speaker))
    return events, dropped


def label_overlaps(
    spurts_by_speaker: Mapping[str, Sequence[Spurt]],
    uncertain: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> tuple[list[OverlapEvent], dict[str, int]]:
    """Label every talkspurt onset that lands inside another speaker's turn."""
    uncertain = uncertain or {}
    tl = _Timeline(spurts_by_speaker)
    events: list[OverlapEvent] = []
    dropped = {"uncertain": 0}
    for spk, spurts in tl.spurts.items():
        for b in spurts:
            incumbent: Spurt | None = None
            for other in tl.spurts:
                if other == spk:
                    continue
                for s in tl.in_range(other, b.start, b.start + 1e-6):
                    if s.bc_like or not (s.start <= b.start - INCUMBENT_MIN_S and s.end > b.start):
                        continue
                    if incumbent is None or s.start < incumbent.start:
                        incumbent = s
            if incumbent is None:
                continue
            s = incumbent
            s_spurts = tl.spurts[s.speaker]
            k = tl.index_of(s)
            s_next = s_spurts[k + 1].start if k + 1 < len(s_spurts) else float("inf")
            look_end = min(s_next, s.end + FLOOR_WINDOW_S)
            window_end = max(b.end, look_end)
            if _overlaps(uncertain.get(spk, ()), b.start, window_end) or _overlaps(
                uncertain.get(s.speaker, ()), b.start, window_end
            ):
                dropped["uncertain"] += 1
                continue
            took_floor = b.end > s.end and tl.floor_time(spk, s.end, look_end) is not None
            if took_floor:
                cls = "barge_in"
            elif b.duration <= BC_MAX_DUR_S:
                cls = "backchannel"
            else:
                cls = "overlap_other"
            events.append(
                OverlapEvent(
                    speaker=spk,
                    incumbent=s.speaker,
                    onset=b.start,
                    offset=b.end,
                    incumbent_end=s.end,
                    overlap_class=cls,
                    lexical_bc=is_backchannel_text(b.words),
                )
            )
    events.sort(key=lambda e: (e.onset, e.speaker))
    return events, dropped


def context_window(decision_time: float, context_s: float = CONTEXT_S) -> tuple[float, float]:
    """Audio window [start, end) ending at the decision point, clipped at 0."""
    return max(0.0, decision_time - context_s), decision_time


def context_text(spurts: Sequence[Spurt], decision_time: float, context_s: float = CONTEXT_S) -> str:
    """The speaker's words from spurts that end inside the context window (causal)."""
    lo = decision_time - context_s
    return " ".join(w for s in spurts if lo < s.end <= decision_time + 1e-9 for w in s.words)
