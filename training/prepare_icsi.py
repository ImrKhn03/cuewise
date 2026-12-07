"""Build Cuewise pause/overlap manifests from the ICSI Meeting Corpus (CC BY 4.0).

Inputs (download once, ~19 MB):
    data/icsi/annotations/icsi_core/ICSI/  <- ICSI_core_NXT.zip
        https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_core_NXT.zip

Usage:
    .venv/bin/python prepare_icsi.py                   # manifests only
    .venv/bin/python prepare_icsi.py --audio sample    # + 2 test meetings of headset-mix audio

ICSI word times come from forced alignment; about 7% of words are untimed. Those spans
become "uncertain" (bounded by their transcript segment) and any example whose label
depends on them is dropped. ICSI speakers recur across most meetings, so the split
grows held-out speaker pools and drops the sessions that would leak a speaker.

Outputs: data/manifests/icsi/{train,val,test}.jsonl and stats.json.
"""
from __future__ import annotations

import argparse
import collections
import xml.etree.ElementTree as ET
from pathlib import Path

import corpus as C

ANN_DIR = C.DATA_DIR / "icsi" / "annotations" / "icsi_core" / "ICSI"
AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/{m}.interaction.wav"
SPEECH_CLASSES = frozenset({"W", "TRUNCW", "LET", "ABBR", "CD", "APOSS"})


def classify(el: ET.Element) -> str | None:
    if el.tag == "w":
        return "word" if el.get("c") in SPEECH_CLASSES else None
    if el.tag == "vocalsound":
        return "vocal"
    return None  # nonvocalsound, pause, comment, disfmarker


def load_sessions(ann_dir: Path = ANN_DIR, ext: str = "flac") -> list[C.Session]:
    by_meeting = collections.defaultdict(list)
    for p in sorted((ann_dir / "Words").glob("*.words.xml")):
        meeting, agent = p.name.split(".")[:2]
        by_meeting[meeting].append((agent, p))
    sessions = []
    for m, files in sorted(by_meeting.items()):
        tracks = {}
        for agent, path in files:
            seg_of, participant = C.read_segments(path, ann_dir / "Segments" / f"{m}.{agent}.segs.xml")
            words, uncertain, vocal = C.resolve_times(C.read_nxt_tokens(path, classify), seg_of)
            if not words and not uncertain:
                continue
            tracks[agent] = C.SpeakerTrack(agent, participant or f"{m}.{agent}", words, uncertain, vocal)
        if tracks:
            sessions.append(
                C.Session("icsi", m, tracks, f"icsi/audio/{m}.interaction.{ext}", "headset_mix",
                          {a: None for a in tracks})
            )
    return sessions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    args = ap.parse_args()
    sessions = load_sessions(ext=args.audio_format)
    urls = {s.session: AUDIO_URL.format(m=s.session) for s in sessions}
    C.run("icsi", sessions, urls, args)


if __name__ == "__main__":
    main()
