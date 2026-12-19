"""Choose a conservative operating point from caller-disjoint, training-only predictions."""
from dataclasses import replace
import json
import numpy as np
from . import indic_project as I
from .integrity import sha
from .regional_fit import FEATURES
from .intent_select import logit

TARGET=I.WORK/"transfer"
REGS=(.1,.3,1.)
MIX=((1.,0.,0.,0.,0.),(.5,.5,.5,.1,0.),(.5,.5,0.,.1,.1),
     (.5,.5,.5,0.,0.),(.25,.75,.3,.1,0.),(.5,.5,.3,.3,0.),(.1,.8,.5,.2,.05))


def overview(y,z):
    return dict(rows=len(y),finished=int(y.sum()),correct=int(sum((z>=0)==y)),
                accepted=int(sum(z[y]>=0)),premature=int(sum(z[~y]>=0)),auc=float(I.roc(y,z)[0]))


def scores(data,fold_id,params):
    # Keep the original 524 diagnostic samples out of these rotations.
    in_fold=np.array([int(v[-8:],16)%4 for v in data.voice])==fold_id
    valid=in_fold&~data.valid
    sub=replace(data,valid=(in_fold|data.valid))
    keep=valid[sub.valid]
    stats=I.moments(sub,FEATURES)
    values={}
    for reg in REGS:
        w=I.fold(stats,reg,params)
        values[reg]=I.components(stats[-1][keep],data.original[valid],w)
    return valid,values


def candidates(data,params):
    score={reg:np.zeros((len(data.pool),5)) for reg in REGS}
    seen=np.zeros(len(data.pool),int)
    for j in range(4):
        ok,values=scores(data,j,params)
        for reg in REGS:
            score[reg][ok]=values[reg]
        seen[ok]+=1
        print("rotation",j,sum(ok),flush=True)
    if not np.array_equal(seen,~data.valid):
        raise ValueError("rotation mismatch")
    return score


def estimate(d,q,ix):
    y=d.labels[ix]
    old=d.original[ix,0]
    lang=d.languages[ix]
    # Use a single threshold across languages. Reserve a margin against the
    # original premature-reply count. No locale inferred at runtime.
    cutoff=float(np.quantile(q[ix][~y],min(.99,1.-.88*(old[~y]>=.5).mean()),method="higher"))
    predictions=q[ix]-cutoff
    per_code=[]
    for i in np.unique(lang):
        sub=lang==i
        per_code.append(I.roc(y[sub],predictions[sub])[0])
    result=overview(y,predictions)
    result.update(threshold=cutoff,macro_auc=float(np.mean(per_code)),worst_auc=float(np.min(per_code)))
    return result


def screen(d,record):
    train=~d.valid
    result=[]
    for reg,vals in record.items():
        for blend in MIX:
            q=vals@blend
            r=estimate(d,q,train)
            rank=.4*r["auc"]+.4*r["macro_auc"]+.1*r["worst_auc"]+.1*r["accepted"]/r["finished"]
            result.append(dict(reg=reg,mix=blend,rank=rank,**r))
    return max(result,key=lambda a:a["rank"]),result


def select():
    d=I.load()
    originals=I.donor()
    record=candidates(d,originals)
    choice,grid=screen(d,record)
    mask=d.valid
    print("train original",overview(d.labels[~mask],logit(d.original[~mask,0])))
    print("choice",choice,flush=True)
    stats=I.moments(d,FEATURES)
    params=I.fold(stats,choice["reg"],originals)
    z=I.components(stats[-1],d.original[mask],params)
    prediction=z@choice["mix"]-choice["threshold"]
    old=overview(d.labels[mask],logit(d.original[mask,0]))
    smart=overview(d.labels[mask],logit(d.reference))
    updated=overview(d.labels[mask],prediction)
    print("validation",old,smart,updated,flush=True)
    diagnostics={}
    for code in I.PHONE:
        index=(d.languages[mask]==list(I.CODES).index(code))
        y=d.labels[mask][index]
        diagnostics[code]=[overview(y,v[index]) for v in (logit(d.original[mask,0]),logit(d.reference),prediction)]
    params.update(mix=np.asarray(choice["mix"],"f"),threshold=np.float32(choice["threshold"]))
    TARGET.mkdir(exist_ok=True)
    path=TARGET/"indic.npz"
    files=[__file__,I.__file__,"eval/indic_transfer.py",str(I.BASE),str(I.FOLDER/"indic.npz"),
           str(I.CACHE/"transfer.npz"),str(I.CACHE/"masked.npz")]+[str(I.CACHE/(c+".npz")) for c in I.PHONE]
    with path.open("xb") as f:
        np.savez(f,**params)
    log=dict(source=I.ORIGIN,donor=I.DONOR_SHA,fit_rows=int((~mask).sum()),voices=len(set(d.voice[~mask])),
             features=FEATURES,choice=choice,grid=grid,weights=sha(path),code={str(k):sha(k) for k in files},
             parent=old,reference=smart,candidate=updated,by_language=diagnostics,
             intercept_note="Threshold set by pooled out-of-fold cutoff at 88% of the original false accepts.")
    with path.with_suffix(".json").open("x") as f:
        json.dump(log,f,indent=2)


def read():
    path=TARGET/"indic.npz"
    info=json.loads(path.with_suffix(".json").read_text())
    if (info["weights"]!=sha(path) or any(sha(p)!=v for p,v in info["code"].items())
            or info["donor"]!=I.DONOR_SHA or tuple(info["features"])!=FEATURES):
        raise ValueError("stale transferred turn classifier")
    with np.load(path) as data:
        return dict(data)


if __name__=="__main__":
    select()
