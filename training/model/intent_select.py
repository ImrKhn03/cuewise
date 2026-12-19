"""Select one additive barge logit from frozen donor outputs on development calls only."""
import json
from itertools import product
import numpy as np
from .intent_copy import plan, WORK, sha


def logit(p):
    q = np.clip(p,1e-5,1-1e-5)
    return np.log(q/(1-q))


def counts(data, fire):
    return {k:dict(caught=int(v[a[:,0]==1].sum()), stops=int(v[a[:,0]==0].sum()),
                   positive=int(a[:,0].sum()),negative=int(len(a)-a[:,0].sum()))
            for k,a in data.items() for v in [fire[k]]}


def evidence(a,frames,mode):
    p = a[:,6:].reshape(len(a),50,5)[:,-frames:]
    floor = p[:,:,2]+p[:,:,3]
    return logit(floor.mean(1) if mode=="mean" else floor.max(1))


def sweep(data):
    base = {n:a[:,1].astype(bool) for n,a in data.items()}
    before = counts(data,base)
    best = (0,0,0,0)
    picked = None
    qualified = 0
    # Only use microphone intent. Never feed the donor the other person's offset.
    for frames,mode in product((3,8,15,25),("mean","max")):
        scores = {n:evidence(a,frames,mode) for n,a in data.items()}
        for factor in (.25,.5,1.,1.5,2.,3.,4.,6.,8.):
            # Sweep a common bias, never one per evaluation domain.
            shifts = np.arange(-4.,4.01,.05).round(2)
            delta = np.zeros((len(shifts),4),int)
            valid = np.ones(len(shifts),bool)
            for n,a in data.items():
                margin = logit(a[:,2])[:,None]+factor*(scores[n][:,None]+shifts)
                act = np.where(a[:,4:5]>0,(margin>=0)&~((a[:,3:4]>=.5)&(a[:,5:6]>0)),base[n][:,None])
                gain = act[a[:,0]==1].sum(0)-before[n]["caught"]
                saved = before[n]["stops"]-act[a[:,0]==0].sum(0)
                valid &= (gain>=0)&(saved>=0)
                if n!="play_room":
                    col = 0 if n.endswith("partner") else 1
                    delta[:,col]+=gain
                    delta[:,col+2]+=saved
            qualified+=int(valid.sum())
            for idx in np.flatnonzero(valid):
                a,b,c,d = map(int,delta[idx])
                rank = (min(a,b),a+b+c+d,-factor,-abs(float(shifts[idx])))
                if rank>best:
                    best = rank
                    picked = dict(frames=frames,mode=mode,factor=factor,shift=float(shifts[idx]))
    if not picked or best[0]<=0:
        raise ValueError("no viable improvement on both conditions")
    fire = {}
    for n,a in data.items():
        s = evidence(a,picked["frames"],picked["mode"])
        margin = logit(a[:,2])+picked["factor"]*(s+picked["shift"])
        fire[n] = np.where(a[:,4]>0,(margin>=0)&~((a[:,3]>=.5)&(a[:,5]>0)),base[n])
    return dict(choice=picked,qualified=qualified,before=before,after=counts(data,fire),rank=best)


def main():
    plan()
    report = json.loads((WORK/"screen.json").read_text())
    if (sha(WORK/"intent.npz")!=report["cache"] or sha(WORK/"plan.json")!=report["plan"]
            or sha("training/model/intent_copy.py")!=report["copy"] or sha("eval/intent_screen.py")!=report["code"]):
        raise ValueError("stale evidence")
    clean = json.loads((WORK/"clean.json").read_text())
    if (clean["filter"]!=sha("python/cuewise/_intent.py") or clean["screen"]!=sha(WORK/"screen.json")
            or clean["code"]!=sha("eval/intent_clean.py")):
        raise ValueError("changed preprocessing")
    trials = {}
    for k,digest in {"intent":report["cache"],**clean["files"]}.items():
        path = WORK/(k+".npz")
        if sha(path)!=digest:
            raise ValueError("changed features")
        with np.load(path,allow_pickle=False) as d:
            try:
                trials[k] = sweep(dict(d))
            except ValueError as e:
                if str(e)!="no viable improvement on both conditions":
                    raise
                trials[k] = None
    name = max((k for k in trials if trials[k]),key=lambda k:trials[k]["rank"])
    result = {**trials[name],"variant":name,"alternatives":trials}
    result.update(code=sha(__file__),screen=sha(WORK/"screen.json"),clean=sha(WORK/"clean.json"))
    with (WORK/"selection.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(name,trials[name])


if __name__=="__main__":
    main()
