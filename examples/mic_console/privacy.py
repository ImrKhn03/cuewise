"""Agent mode's use of the runtime's transcript helpers, which the turn model itself has no output for.

Masking: the words of a caller turn that are personal are muted in a copy of the turn's audio, and listed words are
bleeped. The runtime's own rule finds digits and e-mail addresses; anything else (names, addresses, numbers that
are spoken as words) has to be pointed out, and here that is speech-to-text's entity detection when it is asked
for. A word that should be masked but has no timing withholds the whole recording, as the runtime's guidance says.

Pace: the runtime's rule-based hint for how fast the agent's voice should speak, from the caller's word timings.
"""
from __future__ import annotations

import base64
import math
import re
import sys
from pathlib import Path

RUNTIME = str(Path(__file__).resolve().parents[2] / "python")
if RUNTIME not in sys.path:
    sys.path.insert(0, RUNTIME)

from cuewise import Mask, RedactionStream, Word, suggested_settings, word_masks  # noqa: E402
from cuewise.settings import speaking_rate  # noqa: E402

DETECT = ("", "pii", "pci", "phi", "all")     # what speech-to-text may be asked to find; "" is the built-in rule alone
RUDE = re.compile(r"offens|profan|obscen|vulgar|swear|curs|slur|insult")   # entity types that are bleeped, not muted
MARK = {"mute": "[masked]", "bleep": "[bleep]"}
WORD = re.compile(r"[^\s,]{1,40}")


def options(payload) -> dict | None:
    """The masking settings of a hear request, checked. None when masking is off."""
    asked = payload.get("mask") if isinstance(payload, dict) else None
    if asked is None or asked is False:
        return None
    if not isinstance(asked, dict):
        raise ValueError("mask must be an object")
    detect, bleep, padding = asked.get("detect", ""), asked.get("bleep", []), asked.get("padding_ms", 50)
    if detect not in DETECT:
        raise ValueError("mask.detect must be empty, pii, pci, phi or all")
    if not isinstance(bleep, list) or len(bleep) > 200 or not all(isinstance(w, str) and WORD.fullmatch(w) for w in bleep):
        raise ValueError("mask.bleep must be a list of up to 200 single words")
    if type(padding) is not int or not 0 <= padding <= 500:
        raise ValueError("mask.padding_ms must be a whole number from 0 to 500")
    return dict(detect=detect or None, bleep=bleep, padding_ms=padding)


def _timed(word: dict) -> bool:
    start, end = word.get("start"), word.get("end")
    return all(type(v) in (int, float) and math.isfinite(v) for v in (start, end)) and 0 <= start < end


def _touches(word: dict, entity: dict) -> bool:
    return word.get("at") is not None and word["at"][0] < entity["end"] and entity["start"] < word["at"][1]


def review(pcm: bytes, heard: dict, settings: dict, lead: int = 0) -> dict:
    """What to keep of one caller turn: its text with masked words replaced, the masks in seconds from the start of
    the turn, and the turn's audio with them applied (base64 PCM16, 16 kHz), or the reason there is none."""
    words, pad = heard["words"], settings["padding_ms"]
    personal = [e for e in heard["entities"] if not RUDE.search(e["type"])]
    rude = [e for e in heard["entities"] if RUDE.search(e["type"])]
    masks, text, untimed, found = [], [], 0, {"mute": 0, "bleep": 0}
    for word in words:
        timed = _timed(word)
        one = [Word(word["text"], word["start"], word["end"]) if timed else Word(word["text"], 0.0, 1.0)]
        marked = any(_touches(word, e) for e in personal)
        # The runtime decides: its digit and e-mail rule, the words pointed out to it, and the bleep list.
        mask = (word_masks(one, sensitive=[0] if marked else [], bleep=settings["bleep"], padding_ms=pad) or [None])[0]
        if mask is None and any(_touches(word, e) for e in rude):
            mask = Mask(max(0.0, one[0].start - pad / 1000), one[0].end + pad / 1000, "bleep")
        if mask is None:
            text.append(word["text"])
            continue
        found[mask.kind] += 1
        if not text or text[-1] != MARK[mask.kind]:      # neighbours share one marker
            text.append(MARK[mask.kind])
        if timed:
            masks.append(mask)
        else:
            untimed += 1
    cut = lead / 16000           # the recording and its masks start where the turn starts
    out = dict(text=" ".join(text), muted=found["mute"], bleeped=found["bleep"], recording=None, withheld=None,
               masks=[dict(start=round(max(0.0, m.start - cut), 3), end=round(m.end - cut, 3), kind=m.kind)
                      for m in masks if m.end > cut])
    if not words:
        out.update(text="[not reviewed]", withheld="speech-to-text returned no word timings, so nothing could be checked")
    elif untimed:
        out["withheld"] = f"{untimed} masked word{'s' if untimed > 1 else ''} had no timing"
    else:
        samples = len(pcm) // 2
        stream = RedactionStream(16000, max_buffer_s=samples // 16000 + 1)
        stream.push(pcm[:2 * samples])
        out["recording"] = base64.b64encode(stream.release(samples / 16000, masks)[2 * lead:]).decode()
    return out


def pace(heard: dict) -> dict | None:
    """The runtime's hint for the agent's voice. None when the turn is too short to measure the caller's pace."""
    words = [Word(w["text"], w["start"], w["end"]) for w in heard["words"] if _timed(w)]
    rate = speaking_rate(words)
    if rate is None:
        return None
    return dict(words_per_minute=round(rate), tts_speed=suggested_settings(words).tts_speed)
