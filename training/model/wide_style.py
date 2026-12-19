"""Condition the language weights on the acoustics, folded into a single matrix.

The style projection learns which inputs resemble read speech, telephone audio,
or spoken conversation from training rows alone. It is never supplied at run
time. A shared affine offset adjusts all columns of a style together.
"""
import argparse
from itertools import product
import json
import time
import numpy as np

from . import wide_blend as B
from .integrity import sha

W,L,F,R=B.W,B.L,B.F,B.R
OUT=B.OUT


def style(batch):
    # Training target is the source of a clip, with no individual speaker, file
    # or source identifier in the predictors. Protect every development row.
    w=W.mass(batch,(.3,.24,.18,.28),.55)
    stats=F.moments(batch.data.x,batch.styles,w,4)
    a,b=W.projections(stats,.12,("ridge",))["ridge"]
    return a,b


def adjustment(s,settings):
    if not np.isfinite(s).all() or s.shape[-1]!=4:
        raise ValueError("unexpected channel style")
    v=settings["gate"]
    return v*(s[...,3]-settings["prior"])


def merge(old,new,codes,gates,settings):
    params=B.merge(old,new,codes,settings)
    ix=codes//R.C==3
    params["A"][:,ix]+=settings["gate"]*gates[0][:,3,None]
    params["b"][ix]+=adjustment(gates[1],settings)
    return params


def screen(old,new,codes,val,gate,mask,source):
    base=np.pad(old,((0,0),(0,len(codes)-old.shape[1])))
    logits=val.x@new["A"]+new["b"]
    indices=np.flatnonzero(codes//R.C==3)
    outputs=[]
    for read,phone,domain in product((.25,.5,.75),(0.,.25),(.0,.35,.7)):
        core=dict(read=read,phone=phone,domain=domain,common=1.)
        v=B.routes(codes,core)
        z=base*(1.-v)+logits*v
        for scale,g,offset in product((.40,.55,.68,.8,1.),(0.,3.,6.,9.,12.),(.35,.5,.65,.8)):
            if not g and offset!=.5:
                continue
            settings=dict(**core,gate=g,prior=offset)
            settings["common"]=scale
            z[:,indices]=logits[:,indices]*scale+adjustment(gate,settings)[:,None]
            row=B.guarded(z,new["order"],val,mask)
            gaps={k:v-row["counts"][k] for k,v in B.GOALS.items() if row["counts"][k]<v}
            outputs.append(dict(**settings,**row,gaps=gaps,source=source))
    return sorted(outputs,key=lambda t:(sum(t["gaps"].values()),-t["score"]))


def run(key,names):
    start=time.monotonic()
    batch=W.assemble(True,True,("natural","short"))
    d=batch.data
    val=d.select(d.valid)
    codes,_,order=W.partition(batch)
    mask=L.fair_mask(val)
    base=B.anchor(batch)
    gates=style(batch)
    s=val.x@gates[0]+gates[1]
    print("source accuracy",float(np.mean(s.argmax(1)==batch.styles[d.valid])),
        "means",[(k, np.round(s[val.kind==k,3].mean(),3)) for k in np.unique(val.kind)],
        round(time.monotonic()-start,2),flush=True)
    old=val.x@base["A"]+base["b"]
    rows=[]
    banks={}
    with np.load(F.WEIGHTS,allow_pickle=False) as f:
        previous=dict(f)
    protected=val.select(val.origin=="protect")
    for name in names:
        wide,_=B.read(name,batch,codes)
        banks[name]=wide
        partial=screen(old,wide,codes,val,s,mask,name)
        good=[r for r in partial if not r["gaps"]]
        print(name,len(good),partial[0],round(time.monotonic()-start,2),flush=True)
        rows.extend(partial)
    results=sorted(rows,key=lambda t:(sum(t["gaps"].values()),-t["score"]))
    for chosen in results:
        if chosen["gaps"]:
            raise ValueError("no guarded language solution")
        matrix=banks[chosen["source"]]
        final=merge(previous,matrix,codes,gates,chosen)
        audit=L.evaluate(protected,L.logits(protected,final))
        if all(audit[k][0]>=B.GOALS[k] for k in ("eng","hin","script")):
            break
    else:
        raise ValueError("no preserved language solution")
    selected=merge(base,matrix,codes,gates,chosen)
    q=L.logits(val,selected)
    metrics=L.evaluate(val,q)
    if any(metrics[k][0]!=v for k,v in chosen["counts"].items()):
        raise ValueError("projection count mismatch")
    unseen=val.select(np.isin(val.origin,("protect","common","augmented","fleurs-natural","fleurs-short")))
    probabilities=L.logits(unseen,final)
    grid=np.geomspace(.45,2.5,61)
    ix=val.origin!="protect"
    losses=[F.loss(q[ix],val.y[ix],temp) for temp in grid]
    temp=float(grid[np.argmin(losses)])
    final["A"]/=temp
    final["b"]/=temp
    if not np.array_equal(L.logits(unseen,final).argmax(1),probabilities.argmax(1)):
        raise ValueError("unstable winning class")
    print("selected",chosen,flush=True)
    print("retained",L.evaluate(unseen,probabilities),temp,min(losses),flush=True)
    report=dict(settings=chosen,eligible=True,targets=B.GOALS,readout=metrics,
        parent_development=L.evaluate(val,L.logits(val,base)),retained=dict(before=L.prior(batch),after=L.evaluate(unseen,probabilities)),
        before_refit_by_language=L.label_report(val,q),after_refit_by_language=L.label_report(unseen,probabilities),
        temperature=temp,nll=min(losses),code=sha(__file__),base=sha(B.__file__),source=sha(L.__file__),
        inputs=batch.inputs,plan=sha(W.PLAN),evidence={name:sha(OUT/(name+".npz")) for name in names},
        parent=sha(F.WEIGHTS),reference=sha(F.CHOICE),top=results[:10],codes=L.CODES)
    path=OUT/(key+".npz")
    with path.open("xb") as f:
        np.savez_compressed(f,**final)
    report["weights"]=sha(path)
    with path.with_suffix(".json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("sources",nargs="+")
    a=p.parse_args()
    run(a.name,a.sources)
