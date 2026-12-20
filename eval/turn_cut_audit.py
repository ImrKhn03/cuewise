"""Where did the extra reply decisions after disabling holds occur?

Timing categories are descriptive offline labels only. They never enter a
model input, policy decision, or the eligibility filter for the comparison.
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


def profile(rows, data, old, current):
    cuts = (~data.end) & (old / 1000 >= data.pause) & (current / 1000 < data.pause)
    saved = data.end & (current < old) & (current / 1000 < data.pause)
    reply_gap = data.pause[cuts]*1000 - current[cuts]
    return dict(extra=int(cuts.sum()), earlier_ends=int(saved.sum()),
                per_call=sorted(Counter(data.session[cuts]).values()),
                within_ms={str(t):int(np.count_nonzero(reply_gap <= t+1e-6)) for t in (32,100,200,300,500)},
                categories=dict(Counter(E.group(rows[i]) for i in np.flatnonzero(cuts))),
                decision_by_ms={str(t):int((current[cuts] <= t).sum()) for t in (500,800,1200,1500)})


def main():
    ort.set_default_logger_severity(3)
    current = Cuewise.load(H.P.PARENT).policy
    historical = replace(current, max_hold_ms=1500)
    if current.max_hold_ms or current.timeout_ms != 1500:
        raise ValueError("unexpected current policy")
    reference = F.OUT.parent / "hold-defaults.json"
    expected = json.loads(reference.read_text())
    report = dict(code=sha(__file__), grouping=sha(E.__file__), control=sha(reference), sets={})
    for n in H.P.FIT:
        d = H.data(F.OUT.parent/"reads", E.ROOT, n)
        rows = H.P.select(E.ROOT/"manifests"/n/"val.jsonl")
        t = H.at_reads(d.scores, historical)
        a = H.at_reads(d.scores, current)
        stats = profile(rows,d,t,a)
        if stats["extra"] != expected["sets"][n]["current"]["mid_before_parent"]:
            raise ValueError("wrong cut-in count")
        report["sets"][n] = stats
        print(n,stats,flush=True)
    with (F.OUT/"cut-audit.json").open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
