"""Shared plumbing for ``prepare_ami.py`` and ``prepare_icsi.py``.

NXT word-file parsing, timing repair, example records, speaker-disjoint session
splits, manifest writing and audio download. Label rules live in ``labels.py``.
"""
from __future__ import annotations

import collections
import json
import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import labels as L

DATA_DIR = Path(__file__).resolve().parent / "data"
SPLITS = ("train", "val", "test")
SAMPLE_RATE = 16_000


@dataclass
class Token:
    """One element of an NXT words file, in document order."""

    id: str
    kind: str  # "word" | "gap" | "vocal"
    start: float | None
    end: float | None
    text: str = ""


@dataclass
class SpeakerTrack:
    speaker: str  # session-local NXT agent letter
    global_id: str
    words: list[L.Word]
    uncertain: list[tuple[float, float]] = field(default_factory=list)
    vocal: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class Session:
    corpus: str
    session: str
    tracks: dict[str, SpeakerTrack]
    audio_path: str  # relative to DATA_DIR
    audio_kind: str  # e.g. "headset_mix"; the files are mono, so there is no channel index
    ihm_paths: dict[str, str | None] = field(default_factory=dict)  # planned per-speaker headset files

    @property
    def duration(self) -> float:
        ends = [w.end for t in self.tracks.values() for w in t.words]
        return max(ends, default=0.0)

    @property
    def speakers(self) -> frozenset[str]:
        return frozenset(t.global_id for t in self.tracks.values())


# --- NXT parsing ---------------------------------------------------------------------


def parse_time(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    return float(value)


def read_nxt_tokens(path: Path, classify: Callable[[ET.Element], str | None]) -> list[Token]:
    """Read an NXT words file; ``classify`` maps an element to a kind or None (skip)."""
    out = []
    for el in ET.parse(path).getroot():
        kind = classify(el)
        if kind is None:
            continue
        out.append(
            Token(
                id=el.get(NITE_ID, ""),
                kind=kind,
                start=parse_time(el.get("starttime")),
                end=parse_time(el.get("endtime")),
                text=(el.text or "").strip(),
            )
        )
    return out


HREF = re.compile(r"#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")
NITE_ID = "{http://nite.sourceforge.net/}id"


def read_segments(words_path: Path, segs_path: Path) -> tuple[dict[str, tuple[float, float]], str | None]:
    """Map each words-file element id to its transcript segment's (start, end).

    Handles both ICSI (``starttime``/``endtime``) and AMI (``transcriber_start``/
    ``transcriber_end``) segment files. Also returns the most common ``participant``.
    """
    if not segs_path.exists():
        return {}, None
    order = [el.get(NITE_ID) for el in ET.parse(words_path).getroot()]
    index = {k: i for i, k in enumerate(order)}
    seg_of: dict[str, tuple[float, float]] = {}
    who = collections.Counter()
    for seg in ET.parse(segs_path).getroot():
        start = parse_time(seg.get("starttime") or seg.get("transcriber_start"))
        end = parse_time(seg.get("endtime") or seg.get("transcriber_end"))
        if seg.get("participant"):
            who[seg.get("participant")] += 1
        if start is None or end is None:
            continue
        for child in seg:
            m = HREF.search(child.get("href", ""))
            if not m or m.group(1) not in index:
                continue
            lo = index[m.group(1)]
            hi = index.get(m.group(2) or m.group(1), lo)
            for k in order[lo : hi + 1]:
                seg_of[k] = (start, end)
    return seg_of, (who.most_common(1)[0][0] if who else None)


def merge_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def resolve_times(
    tokens: Sequence[Token],
    segment_of: Mapping[str, tuple[float, float]] | None = None,
    max_fill_s: float = 1.0,
) -> tuple[list[L.Word], list[tuple[float, float]], list[tuple[float, float]]]:
    """Turn raw tokens into timed words plus uncertain and vocal-sound intervals.

    * Half-timed words borrow the missing edge from the neighbouring timed word when it
      is within ``max_fill_s``; otherwise they collapse to a point.
    * Untimed words are dropped and their span becomes *uncertain*: bounded by the
      enclosing segment when ``segment_of`` (token id -> (start, end)) knows it, else
      by the neighbouring timed words.
    * Timed ``gap`` tokens (untranscribable speech) are uncertain; timed ``vocal``
      tokens (laughs, coughs) are returned separately.
    """
    segment_of = segment_of or {}
    speech = [t for t in tokens if t.kind == "word"]
    words: list[L.Word] = []
    uncertain: list[tuple[float, float]] = []
    vocal = [(t.start, t.end) for t in tokens if t.kind == "vocal" and t.start is not None and t.end is not None]
    for t in tokens:
        if t.kind == "gap" and t.start is not None and t.end is not None and t.end > t.start:
            uncertain.append((t.start, t.end))

    def prev_anchor(i: int) -> float | None:
        for t in reversed(speech[:i]):
            if t.end is not None or t.start is not None:
                return t.end if t.end is not None else t.start
        return None

    def next_anchor(i: int) -> float | None:
        for t in speech[i + 1 :]:
            if t.start is not None or t.end is not None:
                return t.start if t.start is not None else t.end
        return None

    for i, t in enumerate(speech):
        s, e = t.start, t.end
        if s is None and e is None:
            p, n = prev_anchor(i), next_anchor(i)
            seg = segment_of.get(t.id)
            if seg is not None:
                lo = seg[0] if p is None else max(seg[0], min(p, seg[1]))
                hi = seg[1] if n is None else min(seg[1], max(n, seg[0]))
            else:
                lo = p if p is not None else (n - 2.0 if n is not None else None)
                hi = n if n is not None else (p + 2.0 if p is not None else None)
            if lo is None or hi is None:
                lo, hi = 0.0, float("inf")  # nothing bounds it: the whole track is unknown
            if hi > lo:
                uncertain.append((lo, hi))
            continue
        if s is None:
            p = prev_anchor(i)
            s = p if p is not None and 0 <= e - p <= max_fill_s else e
        if e is None:
            n = next_anchor(i)
            e = n if n is not None and 0 <= n - s <= max_fill_s else s
        if e < s:
            s, e = e, s
        words.append(L.Word(s, e, t.text))
    words.sort(key=lambda w: (w.start, w.end))
    return words, merge_intervals(uncertain), merge_intervals(vocal)


# --- example records -----------------------------------------------------------------


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def build_examples(sess: Session) -> tuple[list[dict], dict[str, int]]:
    """Label one session and return manifest records (without ``split``) plus drop counts."""
    spurts = {spk: L.build_spurts(spk, tr.words) for spk, tr in sess.tracks.items()}
    uncertain = {spk: tr.uncertain for spk, tr in sess.tracks.items()}
    noise = {spk: tr.vocal for spk, tr in sess.tracks.items()}
    finite_ends = [b for iv in uncertain.values() for _, b in iv if b != float("inf")]
    end = max(sess.duration, max(finite_ends, default=0.0))
    pauses, pdrop = L.label_pauses(spurts, end, uncertain=uncertain, self_noise=noise)
    overlaps, odrop = L.label_overlaps(spurts, uncertain=uncertain)

    def base(spk: str, event: str, t: float) -> dict:
        a, b = L.context_window(t)
        ihm = sess.ihm_paths.get(spk)
        return {
            "id": f"{sess.corpus}/{sess.session}/{spk}/{event}/{t:.3f}",
            "corpus": sess.corpus,
            "session": sess.session,
            "speaker": spk,
            "speaker_global": sess.tracks[spk].global_id,
            "event": event,
            "decision_time": _round(t),
            "audio_path": sess.audio_path,
            "audio_kind": sess.audio_kind,
            "audio_start": _round(a),
            "audio_end": _round(b),
            "sample_rate": SAMPLE_RATE,
            # Own-headset audio only when it is on disk; ihm_source says where it would go.
            "ihm_path": ihm if ihm and (DATA_DIR / ihm).exists() else None,
            "ihm_source": ihm,
            "text_context": L.context_text(spurts[spk], t),
        }

    records = []
    for e in pauses:
        r = base(e.speaker, "pause", e.t0)
        r.update(
            end_of_turn=e.end_of_turn,
            will_continue=e.will_continue,
            overlap_class=None,
            pause_s=_round(e.pause_s),
            floor_taker=e.floor_taker,
            floor_after_s=_round(None if e.floor_time is None else e.floor_time - e.t0),
            self_bc_like=e.self_bc_like,
            onset_in_overlap=e.onset_in_overlap,
        )
        records.append(r)
    for e in overlaps:
        r = base(e.speaker, "overlap", e.decision_time)
        r.update(
            end_of_turn=None,
            will_continue=None,
            overlap_class=e.overlap_class,
            incumbent=e.incumbent,
            onset=_round(e.onset),
            offset_s=_round(e.offset - e.onset),
            incumbent_left_s=_round(e.incumbent_end - e.onset),
            lexical_bc=e.lexical_bc,
        )
        records.append(r)
    dropped = {f"pause_{k}": v for k, v in pdrop.items()} | {f"overlap_{k}": v for k, v in odrop.items()}
    return records, dropped


# --- speaker-disjoint splits ---------------------------------------------------------


def _components(session_speakers: Mapping[str, frozenset[str]]) -> list[list[str]]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, spk in session_speakers.items():
        find("S:" + s)
        for p in spk:
            parent[find("S:" + s)] = find("P:" + p)
    groups = collections.defaultdict(list)
    for s in session_speakers:
        groups[find("S:" + s)].append(s)
    return [sorted(g) for g in groups.values()]


def assign_splits(
    session_speakers: Mapping[str, frozenset[str]],
    weights: Mapping[str, float],
    targets: Mapping[str, float] | None = None,
    preset: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Map each session to train/val/test/dropped so that no speaker spans two splits.

    ``preset`` fixes val/test sessions (e.g. an official partition); remaining sessions
    go to train unless they share a speaker with val/test, in which case they are
    dropped. Without a preset, whole connected components of the session-speaker
    graph are dealt to splits; if one component is too big, held-out speaker pools are
    grown greedily, dropping as little data as possible.
    """
    targets = dict(targets or {"val": 0.1, "test": 0.1})
    total = sum(weights[s] for s in session_speakers)
    out: dict[str, str] = {}
    if preset:
        out.update({s: sp for s, sp in preset.items() if s in session_speakers and sp in ("val", "test")})
    else:
        comps = sorted(_components(session_speakers), key=lambda c: (-sum(weights[s] for s in c), c[0]))
        if sum(weights[s] for s in comps[0]) <= (1 - sum(targets.values())) * total:
            have = {k: 0.0 for k in targets}
            for comp in comps:
                w = sum(weights[s] for s in comp)
                need = {k: targets[k] * total - have[k] for k in targets}
                k = max(need, key=lambda k: (need[k], k))
                if need[k] >= w / 2:
                    have[k] += w
                    out.update({s: k for s in comp})
        else:
            grown = _grow_pools(session_speakers, weights, targets, total)
            if set(grown.values()) == {"val"}:  # only one held-out group exists: make it test
                grown = {s: "test" for s in grown}
            out.update(grown)
    pools = {k: {p for s, sp in out.items() if sp == k for p in session_speakers[s]} for k in ("val", "test")}
    if pools["val"] & pools["test"]:
        raise ValueError(f"val/test share speakers: {sorted(pools['val'] & pools['test'])}")
    held = pools["val"] | pools["test"]
    for s, spk in session_speakers.items():
        if s not in out:
            out[s] = "dropped" if spk & held else "train"
    check_speaker_disjoint(out, session_speakers)
    return out


def _grow_pools(session_speakers, weights, targets, total, iters=30000, seed=0) -> dict[str, str]:
    """Anneal a speaker -> split map; a session is kept only if all its speakers agree.

    Maximises kept hours minus 3x any val/test shortfall and 0.5x any overshoot (a big
    held-out set costs less than dropped data, but must not swallow train). Moves reassign every speaker of one random session, so whole
    meetings move together. If a held-out split cannot be carved out without dropping
    more than it gains, it may stay empty.
    """
    rng = random.Random(seed)
    sessions = sorted(session_speakers)
    splits = ("train",) + tuple(sorted(targets))

    def score(assign: dict[str, str]) -> tuple[float, dict[str, float]]:
        hours = collections.Counter()
        for s in sessions:
            got = {assign[p] for p in session_speakers[s]}
            if len(got) == 1:
                hours[got.pop()] += weights[s]
        short = sum(max(0.0, targets[k] * total - hours[k]) for k in targets)
        over = sum(max(0.0, hours[k] - targets[k] * total) for k in targets)
        return sum(hours.values()) - 3.0 * short - 0.5 * over, hours

    assign = {p: "train" for s in sessions for p in session_speakers[s]}
    cur, _ = score(assign)
    best, best_assign = cur, dict(assign)
    for i in range(iters):
        temp = 0.05 * total * (1 - i / iters) + 1e-9
        s, k = rng.choice(sessions), rng.choice(splits)
        new = dict(assign)
        for p in session_speakers[s]:
            new[p] = k
        val, _ = score(new)
        if val >= cur or rng.random() < pow(2.718281828, (val - cur) / temp):
            assign, cur = new, val
            if cur > best:
                best, best_assign = cur, dict(assign)
    out = {}
    for s in sessions:
        got = {best_assign[p] for p in session_speakers[s]}
        if len(got) == 1 and (k := got.pop()) != "train":
            out[s] = k
    return out


def check_speaker_disjoint(assignment: Mapping[str, str], session_speakers: Mapping[str, frozenset[str]]) -> None:
    seen: dict[str, str] = {}
    for s, split in assignment.items():
        if split == "dropped":
            continue
        for p in session_speakers[s]:
            if seen.setdefault(p, split) != split:
                raise ValueError(f"speaker {p} appears in {seen[p]} and {split} (session {s})")


# --- manifests and summaries ---------------------------------------------------------


def write_manifests(records: Iterable[dict], out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {sp: open(out_dir / f"{sp}.jsonl", "w") for sp in SPLITS}
    counts = collections.Counter()
    try:
        for r in records:
            if r["split"] in files:
                files[r["split"]].write(json.dumps(r, ensure_ascii=False) + "\n")
                counts[r["split"]] += 1
    finally:
        for f in files.values():
            f.close()
    return dict(counts)


def _binary_counts(prefix: str, rows: Sequence[dict]) -> dict[str, int]:
    out = {}
    for key in ("end_of_turn", "will_continue"):
        vals = [r[key] for r in rows]
        out[f"{prefix}_{key}_pos"] = sum(v is True for v in vals)
        out[f"{prefix}_{key}_neg"] = sum(v is False for v in vals)
        out[f"{prefix}_{key}_masked"] = sum(v is None for v in vals)
    return out


def summarize(records: Sequence[dict], assignment: Mapping[str, str], sessions: Sequence[Session]) -> dict:
    hours = collections.Counter()
    nsess = collections.Counter()
    speakers = collections.defaultdict(set)
    for s in sessions:
        sp = assignment[s.session]
        hours[sp] += s.duration / 3600
        nsess[sp] += 1
        speakers[sp] |= s.speakers
    per = {}
    for sp in SPLITS:
        rs = [r for r in records if r["split"] == sp]
        ps = [r for r in rs if r["event"] == "pause"]
        clean = [r for r in ps if not r["self_bc_like"] and not r["onset_in_overlap"]]
        ov = collections.Counter(r["overlap_class"] for r in rs if r["event"] == "overlap")
        per[sp] = {
            "sessions": nsess[sp],
            "speakers": len(speakers[sp]),
            "hours": round(hours[sp], 2),
            "pause": len(ps),
            **_binary_counts("pause", ps),
            "pause_clean": len(clean),
            **_binary_counts("pause_clean", clean),
            "overlap": sum(ov.values()),
            **{f"overlap_{k}": ov.get(k, 0) for k in L.OVERLAP_CLASSES},
        }
    per["dropped_sessions"] = {"sessions": nsess["dropped"], "hours": round(hours["dropped"], 2)}
    return per


# --- shared CLI ----------------------------------------------------------------------


def add_common_args(ap) -> None:
    ap.add_argument("--out", type=Path, default=DATA_DIR / "manifests", help="manifest root")
    ap.add_argument("--audio", choices=("none", "sample", "all"), default="none",
                    help="download headset-mix audio: none, a few test sessions, or every kept session")
    ap.add_argument("--audio-format", choices=("flac", "wav"), default="flac",
                    help="flac is lossless and about half the size of wav")
    ap.add_argument("--sample-sessions", type=int, default=2)
    ap.add_argument("--max-download-gb", type=float, default=20.0,
                    help="refuse to start an audio download larger than this")


def run(corpus: str, sessions: Sequence[Session], audio_urls: Mapping[str, str], args,
        preset: Mapping[str, str] | None = None) -> dict:
    """Label, split and write manifests for one corpus; optionally fetch its audio."""
    weights = {s.session: s.duration for s in sessions}
    session_speakers = {s.session: s.speakers for s in sessions}
    try:
        assignment = assign_splits(session_speakers, weights, preset=preset)
        split_source = "preset" if preset else "automatic"
    except ValueError as err:
        print(f"[{corpus}] preset partition is not speaker-disjoint ({err}); using automatic split")
        assignment = assign_splits(session_speakers, weights)
        split_source = "automatic"
    records, dropped = [], collections.Counter()
    for s in sessions:
        recs, d = build_examples(s)
        for r in recs:
            r["split"] = assignment[s.session]
        records.extend(recs)
        dropped.update(d)
    out = args.out / corpus
    write_manifests(records, out)
    stats = summarize(records, assignment, sessions)
    stats["dropped_events"] = dict(dropped)
    stats["split_source"] = split_source
    stats["assignment"] = dict(sorted(assignment.items()))
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "assignment"}, indent=2))
    if args.audio != "none":
        from audio_fetch import fetch_audio

        fetch_audio(corpus, sessions, assignment, audio_urls, args)
    return stats
