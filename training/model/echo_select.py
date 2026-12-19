"""Freeze an echo projection and check its development tradeoffs by device."""
import json
from dataclasses import replace
from itertools import product
import numpy as np

from . import context_fit as C
from .echo_program import Capture, GROUPS, WORK, count, logit, sha, projection
from .room_echo import predict

DEST=WORK/"transfer"
PATH=DEST/"echo.npz"


def take(g,mask):
    return Capture(*(getattr(g,k)[mask] for k in Capture.__annotations__))


def folds(d):
    # Return leave-one-shard-out predictions. Every matching positive and
    # negative window from a device stays in exactly one fold.
    audio=d["field"]
    result=np.zeros(len(audio.x),int)
    for shard in (1,2,3):
        known=C.load("extra"+str(shard))
        mask=np.isin(audio.call,known.call)
        if np.any(result[mask]!=0) or not np.any(mask):
            raise ValueError("duplicate or missing device")
        result[mask]=shard
    if not np.all(result):
        raise ValueError("incomplete device assignment")
    return result


def score(groups,args,fold_id):
    params=C.parameters(groups,**args)
    result={key:projection(groups[key],params) for key in C.SET}
    g=groups["field"]
    pooled=np.zeros(len(fold_id))
    for j in (1,2,3):
        mask=fold_id==j
        fit=C.parameters(dict(train=groups["train"],field=take(g,~mask)),**args)
        pooled[mask]=projection(take(g,mask),fit)
    result["field"]=pooled
    return result


def tune(groups,values,fold_id):
    # Favor similar error rates and a margin on new playback devices even
    # if a more permissive cutoff scores better on the development shard.
    ts=np.linspace(.55,.95,201)
    candidates=[]
    for lo,hi,mix in product((0.,.001,.03),(.95,.995,1.),(.0,.005,.015,.025,.035,.05)):
        stats={}
        mask=np.ones(len(ts),bool)
        for k,lim in zip((*C.SET,"field"),((365,5,0,0),(543,23,7,0),(234,0,0,1),(186,3,3,0),(701,12,12,8)),strict=True):
            g=groups[k]
            z=values[k]+mix*logit(g.original)
            z=np.where(g.active&(g.original>=lo)&(g.original<hi),z,np.where(g.original>=.5,2.,-2.))
            t,f,q,i=stats[k]=C.checks(g,z,ts)
            mask&=(t>=lim[0])&(f<=lim[1])&(q<=lim[2])&(i<=lim[3])
            if not mask.any():
                break
        if not mask.any():
            continue
        for j in (1,2,3):
            m=fold_id==j
            stats["shard"+str(j)]=C.checks(take(g,m),z[m],ts)
        ids=np.flatnonzero(mask)
        t0,f0,t1,f1=stats["real"][0],stats["real"][1],stats["field"][0],stats["field"][1]
        per_shard=np.array([stats["shard"+str(j)][0]/sum(g.y[fold_id==j]) for j in (1,2,3)])
        utility=(t0-.7*f0+t1*.52-f1*1.8+per_shard.min(0)*90.+stats["val"][0]*.17
                 +stats["history"][0]*.11+stats["room"][0]*.25-stats["history"][2]*1.2-stats["room"][3]*2)
        # Favor cuts that still meet the guardrails with a small change of score.
        room=np.minimum(ids-ids[0],ids[-1]-ids)
        i=ids[(utility[ids]+np.minimum(4,room)*.6).argmax()]
        candidates.append(dict(utility=round(float(utility[i]),3),blend=mix,low=lo,high=hi,
                               cut=round(float(ts[i]),5),slope=12.,
                               counts={k:[int(v[i]) for v in score] for k,score in stats.items()}))
    return max(candidates,key=lambda v:v["utility"],default=None)


def screen():
    d=C.all_data()
    fold_id=folds(d)
    results=[]
    for cross,shrink,mass in product((.3,1.5,4.,10.),(.003,.01,.04),(.4,1.,3.)):
        args=dict(cross=cross,shrink=shrink,mass=mass)
        values=score(d,args,fold_id)
        result=tune(d,values,fold_id)
        if result:
            results.append(dict(**result,fit=args))
            print(args,result["utility"],result["counts"]["real"],result["counts"]["field"],flush=True)
        else:
            print(args,"no feasible cut",flush=True)
    with (WORK/"cross_device.json").open("x") as f:
        json.dump(sorted(results,key=lambda r:-r["utility"]),f,indent=2)


def export():
    grid=WORK/"cross_device.json"
    record=json.loads(grid.read_text())
    if not record:
        raise ValueError("no eligible echo weights")
    best=record[0]
    d=C.all_data()
    params=C.parameters(d,**best["fit"])
    config={k:best[k] for k in ("blend","low","high","cut","slope")}
    for k in C.SET:
        g=d[k]
        if count(g,predict(g,params,**config)>=.5)!=best["counts"][k]:
            raise ValueError("count mismatch "+k)
    DEST.mkdir(exist_ok=True)
    with PATH.open("xb") as f:
        np.savez(f,**params)
    code=[__file__,"training/model/context_fit.py","training/model/echo_program.py",
          "training/model/room_echo.py",str(grid)]
    with PATH.with_suffix(".json").open("x") as f:
        json.dump(dict(selection=best,settings=config,weights=sha(PATH),code={p:sha(p) for p in code}),f,indent=2)
    print(best)


def read():
    info=json.loads(PATH.with_suffix(".json").read_text())
    if sha(PATH)!=info["weights"] or any(sha(p)!=v for p,v in info["code"].items()):
        raise ValueError("changed echo classifier")
    with np.load(PATH) as f:
        return dict(f),info["settings"]


if __name__=="__main__":
    import sys
    {"screen":screen,"export":export}[sys.argv[1]]()
