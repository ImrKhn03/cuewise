"""Build Cuewise pause/overlap manifests from the AMI Meeting Corpus (CC BY 4.0).

Inputs (download once, ~95 MB of zips):
    data/ami/annotations/ami_manual/  <- ami_public_manual_1.6.2.zip (transcripts, segments)
    data/ami/annotations/ami_auto/    <- ami_public_auto_1.5.1.zip, folders
                                         ASR/ASR_AS_CTM_v1.0_feb07 and
                                         wordAlignment/ASR_AS_CTM_v1.0_feb07
        https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/

Why two annotation sets: the manual word times run back to back inside each transcript
segment (91.5% of word pairs have a zero gap), so pauses shorter than a segment break
are invisible. Word *timings* therefore come from the AMI ASR system's decoding
(it marks silences), mapped onto the manual words through the published sclite
alignment. Manual words the ASR deleted are "uncertain" inside their segment; ASR
insertions that no other speaker explains (not crosstalk) are uncertain too. Words and
backchannel text always come from the manual transcript.

Usage:
    .venv/bin/python prepare_ami.py                    # manifests only
    .venv/bin/python prepare_ami.py --audio sample     # + 2 test meetings of headset-mix audio
    .venv/bin/python prepare_ami.py --audio all        # every kept meeting (asks size first)

Outputs: data/manifests/ami/{train,val,test}.jsonl and stats.json.
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import corpus as C
import labels as L

ANN_DIR = C.DATA_DIR / "ami" / "annotations"
ASR_RUN = "ASR_AS_CTM_v1.0_feb07"
AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav"

# Official "Full-corpus-ASR" partition (groups.inf.ed.ac.uk/ami/corpus/datasets.shtml):
# SB is the dev set, SC the evaluation set. Everything else is training unless it shares
# a speaker with SB/SC, in which case corpus.assign_splits drops it.
AMI_DEV = ("ES2011", "IS1008", "TS3004", "IB4001", "IB4002", "IB4003", "IB4004", "IB4010", "IB4011")
AMI_EVAL = ("ES2004", "IS1009", "TS3003", "EN2002")


def classify(el: ET.Element) -> str | None:
    if el.tag == "w":
        return None if el.get("punc") == "true" else "word"
    if el.tag == "gap":
        return "gap"
    if el.tag == "vocalsound":
        return "vocal"
    return None  # disfmarker, transformerror, ...


def official_preset(meetings) -> dict[str, str]:
    preset = {}
    for m in meetings:
        if m[:6] in AMI_DEV:
            preset[m] = "val"
        elif m[:6] in AMI_EVAL:
            preset[m] = "test"
    return preset


def read_asr(asr_words: Path, alignment: Path):
    """Return (manual word id -> (start, end)) for C/S pairs, and insertion intervals."""
    if not asr_words.exists() or not alignment.exists():
        return {}, []
    times = {}
    for el in ET.parse(asr_words).getroot():
        if el.tag == "w":
            s, e = C.parse_time(el.get("starttime")), C.parse_time(el.get("endtime"))
            if s is not None and e is not None:
                times[el.get(C.NITE_ID)] = (s, e)
    ref_times, insertions = {}, []
    for pair in ET.parse(alignment).getroot():
        roles = {}
        for ptr in pair:
            m = C.HREF.search(ptr.get("href", ""))
            if m:
                roles[ptr.get("role")] = m.group(1)
        kind = pair.get("type")
        asr = times.get(roles.get("asr"))
        if kind in ("C", "S") and asr and "reference" in roles:
            ref_times[roles["reference"]] = asr
        elif kind == "I" and asr:
            insertions.append(asr)
    return ref_times, insertions


def load_track(ann_dir: Path, m: str, agent: str):
    manual = ann_dir / "ami_manual"
    words_path = manual / "words" / f"{m}.{agent}.words.xml"
    tokens = C.read_nxt_tokens(words_path, classify)
    ref_times, insertions = read_asr(
        ann_dir / "ami_auto" / "ASR" / ASR_RUN / f"{m}.{agent}.words.xml",
        ann_dir / "ami_auto" / "wordAlignment" / ASR_RUN / f"{m}.{agent}.wordalign.xml",
    )
    for t in tokens:
        if t.kind == "word":  # manual times are segment-coarse: keep only ASR-aligned times
            t.start, t.end = ref_times.get(t.id, (None, None))
    seg_of, _ = C.read_segments(words_path, manual / "segments" / f"{m}.{agent}.segments.xml")
    words, uncertain, vocal = C.resolve_times(tokens, seg_of)
    return words, uncertain, vocal, insertions


def add_unexplained_insertions(tracks: dict[str, C.SpeakerTrack], insertions: dict[str, list]) -> None:
    """ASR insertions overlapping another speaker's word are crosstalk; others are unknown."""
    spurts = {a: L.build_spurts(a, t.words) for a, t in tracks.items()}
    for agent, ins in insertions.items():
        extra = []
        for s, e in ins:
            crosstalk = any(
                sp.start < e and sp.end > s for other, sps in spurts.items() if other != agent for sp in sps
                if sp.start < e + 30 and sp.end > s - 30
            )
            if not crosstalk:
                extra.append((s, e))
        tracks[agent].uncertain = C.merge_intervals(tracks[agent].uncertain + extra)


def load_sessions(ann_dir: Path = ANN_DIR, ext: str = "flac") -> list[C.Session]:
    root = ET.parse(ann_dir / "ami_manual" / "corpusResources" / "meetings.xml").getroot()
    sessions = []
    for meeting in root.findall("meeting"):
        m = meeting.get("observation")
        tracks, ihm, insertions = {}, {}, {}
        for spk in meeting.findall("speaker"):
            agent = spk.get("nxt_agent")
            if not (ann_dir / "ami_manual" / "words" / f"{m}.{agent}.words.xml").exists():
                continue
            words, uncertain, vocal, insertions[agent] = load_track(ann_dir, m, agent)
            tracks[agent] = C.SpeakerTrack(agent, spk.get("global_name"), words, uncertain, vocal)
            ihm[agent] = f"ami/audio/{m}.Headset-{spk.get('channel')}.{ext}"
        if tracks:
            add_unexplained_insertions(tracks, insertions)
            sessions.append(
                C.Session("ami", m, tracks, f"ami/audio/{m}.Mix-Headset.{ext}", "headset_mix", ihm)
            )
    return sorted(sessions, key=lambda s: s.session)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    args = ap.parse_args()
    sessions = load_sessions(ext=args.audio_format)
    urls = {s.session: AUDIO_URL.format(m=s.session) for s in sessions}
    C.run("ami", sessions, urls, args, preset=official_preset(s.session for s in sessions))


if __name__ == "__main__":
    main()
