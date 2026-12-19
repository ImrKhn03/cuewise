"""Freeze a speaker-calibrated live readout with the earlier floor logit as a prior."""
from pathlib import Path
import json
import numpy as np
from . import overlap_transport as O
from .integrity import sha

DEST=O.OUT/"live.npz"


def choose():
    training=O.calibration("live")
    original,development=O.evaluation("live")
    # The first stage adds a discounted floor prior. Re-estimate its
    # intercept on the training speakers held out of the linear solve.
    early_spec=("intent",[4],6.,1.,True)
    late_spec=("live",[],.01,1.,True)
    left=O.learn(training,500,early_spec)*9.
    left[0]+=.4
    right=O.learn(training,800,late_spec)*9.
    def cutoff(w,delay,quantile):
        z=[]
        for g in training.values():
            sel=g.holdout&g.active&g.at(delay)&g.aligned&~g.y
            z.append(g.x[sel]@w[:-1]+w[-1])
        return np.percentile(np.concatenate(z),quantile)
    left[-1]-=cutoff(left,500,99.9)
    right[-1]-=cutoff(right,800,97.5)
    w=np.column_stack([left,right]).astype("f")
    results={}
    for k,d in development.items():
        old=O.original(original[k])
        new=O.actual(d,w)
        if new[0]<old[0] or np.any(new[1:4]>old[1:4]):
            raise ValueError("regression in development counts "+k)
        results[k]=dict(parent=old.tolist(),selected=new.tolist())
    files=[__file__,O.__file__,str(O.S.PATH),str(O.S.PATH.with_suffix(".json"))]
    with DEST.open("xb") as f:
        np.savez(f,w=w)
    report=dict(early=early_spec,late=late_spec,early_prior=.4,percentiles=[99.9,97.5],slope=9.,
                order=["correct","false_stops","wrong_onset","before_onset","early_correct"],results=results,
                code={str(p):sha(p) for p in files},weights=sha(DEST))
    with DEST.with_suffix(".json").open("x") as f:
        json.dump(report,f,indent=2)
    print(results)


def read(path=DEST):
    report=json.loads(path.with_suffix(".json").read_text())
    if sha(path)!=report["weights"] or any(sha(p)!=v for p,v in report["code"].items()):
        raise ValueError("changed overlap readout")
    with np.load(path) as f:
        return f["w"]


if __name__=="__main__":
    choose()
