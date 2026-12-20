"""Sort each policy's development cut-ins by the words around the pause and by what the partner did, and check
whether Whisper base can label the sets that have no transcript.

Each pause is sorted by eval/turn_cut_words.py's stop_kind: mid-clause when the last word before it has no
sentence-final punctuation, unread when no word covers the speech that ended there. Open Yap is labelled from its
reference transcript. Whisper's labels count for Perit and task calls only if they agree with that reference on at
least 85% of the Open Yap pauses both read. Partner activity is eval/turn_errors.py's energy group. Each read is scored on how well it tells
finished sentences from mid-clause stops, over the labelled pauses still silent when it is taken.

    .venv-train/bin/python -I eval/turn_cut_real.py
"""
from collections import Counter
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "training"), str(REPO / "python"), str(REPO / "eval")]

import numpy as np

from model import turn_finish as F
from model.integrity import sha
import turn_cut_words as W
import turn_errors as E
import turn_hold as H

SETS = ("open_yap", "perit", "otospeech_task")
POLICIES = ("historical", "no_hold", "smart_turn")
FIRST_AUDIO_MS = (0, 200, 300, 500, 800)
AGREEMENT = .85
READS = (("end_of_turn", 1), ("will_continue", -1), ("sentence_complete", 1), ("smart_turn", 1))


def key(case):
    return case["session"], case["speaker"], case["start_s"]


def whisper(case):
    return W.stop_kind(case["words"], case["start_s"], case["pause_ms"] / 1000)


def reference(case):
    return W.around(dict(session=case["session"], speaker=case["speaker"], decision_time=case["start_s"]),
                    case["pause_ms"] / 1000)["kind"]


def pairs(first, second):
    return {f"{a} / {b}": n for (a, b), n in sorted(Counter(zip(first, second)).items())}


def check(cases, labels):
    manual = {key(c): c["label"] for c in json.loads((F.OUT / "cut-review.json").read_text())["cases"]}
    found = [(whisper(c), labels[key(c)]) for c in cases]
    read = [(a, b) for a, b in found if "unread" not in (a, b)]
    agree = sum(a == b for a, b in read)
    reviewed = [c for c in cases if key(c) in manual]
    return dict(agreement=round(agree / len(read), 3), usable=agree >= AGREEMENT * len(read),
                whisper_vs_reference=pairs(*zip(*found)),
                whisper_vs_manual=pairs([whisper(c) for c in reviewed], [manual[key(c)] for c in reviewed]),
                reference_vs_manual=pairs([labels[key(c)] for c in reviewed], [manual[key(c)] for c in reviewed]))


def separate(name, transcripts, labels):
    selected = H.P.select(E.ROOT / "manifests" / name / "val.jsonl")
    rows = {(r["session"], r["speaker"], float(r["decision_time"])): i for i, r in enumerate(selected)}
    if len(rows) != len(selected):
        raise ValueError("rows share a session, speaker and time")
    cases = transcripts["cases"]
    index = np.array([rows[key(c)] for c in cases])
    group = np.array([E.group(selected[i]) for i in index])
    label = np.array([labels[key(c)] for c in cases]) if labels else None
    out = {}
    for p in POLICIES:
        cut = np.array([c["cut"][p] for c in cases])
        if cut.sum() != transcripts["counts"][p]:
            raise ValueError("cut-ins differ from the transcribed counts")
        out[p] = dict(cut_ins=int(cut.sum()), by_partner=dict(Counter(group[cut]).most_common()))
        if label is not None:
            real = cut & (label == "mid-clause")
            gap = np.array([c["gap_ms"].get(p, 0.0) for c in cases])
            out[p].update(words=dict(Counter(label[cut]).most_common()),
                          mid_clause_by_partner=dict(Counter(group[real]).most_common()),
                          mid_clause_playing={str(ms): int((real & (gap > ms)).sum()) for ms in FIRST_AUDIO_MS})
    if label is not None:
        scores = H.data(F.OUT.parent / "reads", E.ROOT, name).scores[index]
        pause_ms = np.array([c["pause_ms"] for c in cases])
        out["auroc_by_read"] = {}
        for t, ms in enumerate(H.P.READS):
            silent = (label != "unread") & (pause_ms > ms)
            finished = label[silent] == "finished"
            out["auroc_by_read"][str(ms)] = dict(
                finished=int(finished.sum()), mid_clause=int((~finished).sum()),
                **{r: round(E.auroc(sign * scores[silent, t, H.P.COLUMNS.index(r)], finished), 3) for r, sign in READS})
    return out


def main():
    paths = {n: F.OUT / f"cut-transcripts-{n}.json" for n in SETS}
    data = {n: json.loads(p.read_text()) for n, p in paths.items()}
    reference_labels = {key(c): reference(c) for c in data["open_yap"]["cases"]}
    checked = check(data["open_yap"]["cases"], reference_labels)
    sets = {n: separate(n, d, reference_labels if n == "open_yap" else
                        {key(c): whisper(c) for c in d["cases"]} if checked["usable"] else None)
            for n, d in data.items()}
    report = dict(code=sha(Path(__file__)), split=sha(REPO / "eval" / "turn_cut_words.py"), sources={n: sha(p) for n, p in paths.items()},
                  open_yap_check=checked, sets=sets)
    with (F.OUT / "cut-real.json").open("x") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
