"""Words around the cut-ins that removing the continuation hold added, and how soon each caller resumed.

A cut-in decision is heard only if the caller is still silent when the host's first audio would start, L ms
after the decision. Times are on the nominal read clock of eval/turn_cut_audit.py, before 32 ms packet rounding.
Only open_yap has word-timed transcripts (training/data/open_yap/sessions); the other sets are timed, not read.
A word belongs to the side of the pause where its midpoint falls: automatic transcripts stretch the words at either
edge of a pause into the silence. A pause whose last word before it ends more than 1 s before the pause starts is
unread: the transcript missed the speech that ended there.

    PYTHONPATH=training:python:eval .venv-train/bin/python eval/turn_cut_words.py
"""
from collections import Counter
from dataclasses import replace
import json

import numpy as np
import onnxruntime as ort

from cuewise import Cuewise
from model import turn_finish as F
from model.integrity import sha
import turn_errors as E
import turn_hold as H

FIRST_AUDIO_MS = (0, 100, 200, 300, 500, 800)
COVER_S = 1.0


def heard(pause_s, deadline_ms, unfinished):
    cut = unfinished & (deadline_ms / 1000 < pause_s)
    gap = pause_s * 1000 - deadline_ms
    return {str(ms): int((cut & (gap > ms)).sum()) for ms in FIRST_AUDIO_MS}


def spoken(words, start, stop):
    return [w for w in words if w["type"] == "word" and w["start"] < stop and w["end"] > start]


def split(words, start, pause_s):
    middle = start + pause_s / 2
    return ([w for w in words if (w["start"] + w["end"]) / 2 < middle],
            [w for w in words if (w["start"] + w["end"]) / 2 >= middle])


def stop_kind(words, start, pause_s):
    before, _ = split(words, start, pause_s)
    if not before or before[-1]["end"] < start - COVER_S:
        return "unread"
    return "finished" if before[-1]["word"].rstrip("\"')]").endswith((".", "?", "!")) else "mid-clause"


def around(row, pause_s):
    tracks = json.loads((E.ROOT / "open_yap" / "sessions" / f'{row["session"]}.json').read_text())["transcripts"]
    own = [w for w in tracks[row["speaker"].lower()]["words"] if w["type"] == "word"]
    other = tracks["b" if row["speaker"].lower() == "a" else "a"]["words"]
    start = float(row["decision_time"])
    stop = start + pause_s
    before, after = split(own, start, pause_s)
    before, after = before[-8:], after[:8]
    return dict(before=" ".join(w["word"] for w in before), after=" ".join(w["word"] for w in after),
                partner=" ".join(w["word"] for w in spoken(other, start, stop)),
                last_word_end_offset_s=round(before[-1]["end"] - start, 3) if before else None,
                resume_offset_s=round(after[0]["start"] - stop, 3) if after else None,
                kind=stop_kind(own, start, pause_s))


def main():
    ort.set_default_logger_severity(3)
    current = Cuewise.load(H.P.PARENT).policy
    historical = replace(current, max_hold_ms=1500)
    if current.max_hold_ms or current.timeout_ms != 1500:
        raise ValueError("unexpected current policy")
    audit = json.loads((F.OUT / "cut-audit.json").read_text())
    report = dict(code=sha(__file__), audit=sha(F.OUT / "cut-audit.json"), sets={}, cases=[])
    for n in H.P.FIT:
        d = H.data(F.OUT.parent / "reads", E.ROOT, n)
        rows = H.P.select(E.ROOT / "manifests" / n / "val.jsonl")
        old, new = H.at_reads(d.scores, historical), H.at_reads(d.scores, current)
        smart = np.where(d.scores[:, 0, -1] > .5, 200., 1500.) if d.scores.shape[-1] > 2 else None
        added = (~d.end) & (old / 1000 >= d.pause) & (new / 1000 < d.pause)
        if added.sum() != audit["sets"][n]["extra"]:
            raise ValueError("cut-ins differ from the audit")
        report["sets"][n] = dict(added=int(added.sum()), sessions=len(set(d.session)),
                                 heard_added=heard(d.pause[added], new[added], np.ones(added.sum(), bool)),
                                 heard_historical=heard(d.pause, old, ~d.end), heard_current=heard(d.pause, new, ~d.end),
                                 **({"heard_smart_turn": heard(d.pause, smart, ~d.end)} if smart is not None else {}))
        for i in np.flatnonzero(added):
            case = dict(set=n, session=rows[i]["session"], speaker=rows[i]["speaker"], start_s=float(rows[i]["decision_time"]),
                        pause_ms=round(float(d.pause[i]) * 1000), decision_ms=float(new[i]),
                        gap_ms=round(float(d.pause[i]) * 1000 - float(new[i]), 1), energy_group=E.group(rows[i]))
            if n == "open_yap":
                case.update(around(rows[i], float(d.pause[i])))
            report["cases"].append(case)
    words = [c for c in report["cases"] if "before" in c]
    report["open_yap_words"] = dict(cases=len(words),
                                    kinds=dict(Counter(c["kind"] for c in words).most_common()),
                                    partner_spoke=sum(bool(c["partner"]) for c in words),
                                    by_energy_group={g: dict(Counter(c["kind"] + (", partner spoke" if c["partner"] else "") for c in words
                                                                     if c["energy_group"] == g).most_common())
                                                     for g in sorted({c["energy_group"] for c in words})})
    with (F.OUT / "cut-words.json").open("x") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=1, default=str))


if __name__ == "__main__":
    main()
