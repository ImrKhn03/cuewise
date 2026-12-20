"""Verify the noisy first-read sample and compare Smart Turn on the same audio."""
import json
import numpy as np
import onnxruntime as ort
from cuewise import Cuewise
from model.integrity import sha
from model.record_reads import GRAPHS
import turn_denoise as D


def run():
    ort.set_default_logger_severity(3)
    source = D.OUT/"result.json"
    report = json.loads(source.read_text())
    if (report["source"]!=sha(D.__file__) or report["model"]!=sha(D.B.SOURCE)
            or report["teacher"]!=sha(D.T.ARCHIVE)):
        raise ValueError("source changed")
    model = Cuewise.load(GRAPHS["smart"], threads=3)
    baseline = Cuewise.load(D.B.SOURCE, threads=3)
    rows = iter(report["rows"])
    counts = {}
    for name in D.V.P.FIT:
        for key,x,end,kind in D.samples(name):
            row = next(rows)
            if (key,end,kind)!=(row["id"],row["end"],row["noise"]):
                raise ValueError("changed samples")
            noise = D.mix(x,kind,np.random.default_rng(int(key[:16],16)))
            for case,signal in [("clean",x),("noisy",noise)]:
                check = baseline.probabilities(signal)["end_of_turn"]
                if abs(check-row["finish"][case])>1e-6:
                    raise ValueError("changed score")
                yes = model.probabilities(signal)["end_of_turn"]>.5
                result = counts.setdefault(case,dict(correct=0,finishes=0,cuts=0))
                result["correct"] += int(yes==end)
                result["finishes"] += int(yes and end)
                result["cuts"] += int(yes and not end)
    if next(rows,None) is not None:
        raise ValueError("extra observations")
    out = dict(source=sha(__file__),reference=sha(source),smart=sha(GRAPHS["smart"]),scores=counts)
    (D.OUT/"smart.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    run()
