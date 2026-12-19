"""Second exploratory transfer. Rank by false stops avoided in every development group."""
from itertools import product
import json
import numpy as np
import onnx

from .intent_copy import WORK, PARENT, plan, sha
from .intent_select import evidence, logit, counts
from .intent_build import attach

CAUTIOUS = WORK/"conservative/cuewise-full.onnx"


def choose(data):
    base = {n:a[:,1].astype(bool) for n,a in data.items()}
    before = counts(data,base)
    best = None
    for frames,mode in product((3,8,15,25),("mean","max")):
        scores = {n:evidence(a,frames,mode) for n,a in data.items()}
        for factor in (.25,.5,1.,1.5,2.,3.,4.,6.,8.):
            shifts = np.arange(-4.,4.01,.05).round(2)
            valid = np.ones(len(shifts),bool)
            gain = np.zeros((len(shifts),2),int)
            saved = np.zeros(len(shifts),int)
            flags = {}
            for n,a in data.items():
                v = logit(a[:,2])[:,None]+factor*(scores[n][:,None]+shifts)
                act = np.where(a[:,4:5]>0,(v>=0)&~((a[:,3:4]>=.5)&(a[:,5:6]>0)),base[n][:,None])
                flags[n] = act
                extra = act[a[:,0]==1].sum(0)-before[n]["caught"]
                fewer = before[n]["stops"]-act[a[:,0]==0].sum(0)
                valid &= (extra>=0)&(fewer>=int(n!="play_room"))
                if n!="play_room":
                    gain[:,int(n.endswith("_dev"))]+=extra
                    saved+=fewer
            for i in np.flatnonzero(valid & (gain.min(1)>0)):
                rank = (int(saved[i]),int(gain[i].min()),int(gain[i].sum()),-factor,-abs(float(shifts[i])))
                if best is None or rank>best["rank"]:
                    picked = dict(frames=frames,mode=mode,factor=factor,shift=float(shifts[i]))
                    best = dict(choice=picked,before=before,rank=rank,
                                after=counts(data,{n:t[:,i] for n,t in flags.items()}))
    if best is None:
        raise ValueError("no qualifying conservative edit")
    return best


def main():
    plan()
    info = json.loads((WORK/"clean.json").read_text())
    if (info["files"]["both"]!=sha(WORK/"both.npz") or info["filter"]!=sha("python/cuewise/_intent.py")
            or sha("training/model/intent_build.py")!=json.loads((WORK/"trial.json").read_text())["code"]):
        raise ValueError("different sources")
    with np.load(WORK/"both.npz",allow_pickle=False) as d:
        result = choose(dict(d))
    m = onnx.load(PARENT)
    attach(m,result["choice"])
    CAUTIOUS.parent.mkdir(exist_ok=True)
    with CAUTIOUS.open("xb") as f:
        f.write(m.SerializeToString())
    result.update(code=sha(__file__),model=sha(CAUTIOUS),plan=sha(WORK/"followup-plan.json"),parent=sha(PARENT))
    with (WORK/"conservative.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(result)


if __name__=="__main__":
    main()
