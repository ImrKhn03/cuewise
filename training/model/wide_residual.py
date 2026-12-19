"""Small residual changes in frozen intent coordinates at each read time."""
import argparse
from itertools import product
import json
import time
import numpy as np

from . import wide_intent as I
from .integrity import sha

AMOUNTS=(.03,.075,.15,.25,.4)
OFFSETS=(-.12,-.05,0.,.05,.12)


def blend(train,ms,parent,live):
    # Generate one direction per fit. Reset the location and scale to
    # the operating point of the original column on held training calls.
    basis,rows=I.create(train,ms,parent,live)
    n=len(I.SPECS)*len(I.SLOPES)*(len(I.PENALTIES) if live else 1)
    own=basis[:,1:n+1].astype("d")
    mask=lambda g:g.at(ms)&g.active&g.holdout&~g.veto
    x=np.vstack([g.x[mask(g)] for g in train.values()])
    neg=np.concatenate([~(g.y&g.aligned)[mask(g)] for g in train.values()])
    projected=x@own[:-1]+own[-1]
    base=x@parent[:-1]+parent[-1]
    if not (np.any(neg) and np.any(~neg) and np.isfinite(projected).all()):
        raise ValueError("insufficient held recordings")
    q=float(np.mean(base[neg]<0))
    scale=base.std()/np.maximum(.05,projected.std(0))
    own[-1]-=np.quantile(projected[neg],q,axis=0)
    own*=scale
    own[-1]+=np.quantile(base[neg],q)
    params=[{k:v for k,v in row.items() if k not in ("q","mix")} for row in rows[1:n+1]]
    columns=[parent[:,None]]
    configs=[dict(parent=True)]
    for delta in OFFSETS:
        if delta:
            copy=parent.copy()
            copy[-1]+=delta
            columns.append(copy[:,None])
            configs.append(dict(parent=True,offset=delta))
    for alpha,delta in product(AMOUNTS,OFFSETS):
        v=(1.-alpha)*parent[:,None]+alpha*own
        v[-1]+=delta
        columns.append(v)
        configs.extend(dict(**p,amount=alpha,offset=delta,q=q) for p in params)
    result=np.column_stack(columns).astype("f")
    if result.shape!=(I.D+1,len(configs)) or not np.isfinite(result).all():
        raise ValueError("invalid residual bank")
    return result,configs


def screen(name,width,out=None,echo=None):
    start=time.monotonic()
    live=name=="live"
    train,valid,parent=I.data(name,echo)
    banks=[blend(train,ms,parent[:,i],live) for i,ms in enumerate((500,800))]
    print("directions",name,[w.shape[-1] for w,_ in banks],round(time.monotonic()-start,2),flush=True)
    chosen,record=I.evaluate(train,valid,banks,live,width)
    print(record["settings"],record["holdout"],record["gain"],record["eligible"],flush=True)
    for k,row in record["summary"].items():
        print(k,row["parent"],row["chosen"])
    print("elapsed",round(time.monotonic()-start,2))
    if out:
        I.OUT.mkdir(exist_ok=True,parents=True)
        path=I.OUT/(out+".npz")
        with path.open("xb") as f:
            np.savez_compressed(f,**I.pack(chosen))
        record.update(plan=sha(I.PLAN),mode=name,code=sha(__file__),base=sha(I.__file__),
                      parent=sha(I.O.OUT/(name+".npz")),weights=sha(path))
        with path.with_suffix(".json").open("x") as f:
            json.dump(record,f,indent=2)
    return chosen,record


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("live","fixed"))
    p.add_argument("--width",type=int,default=36)
    p.add_argument("--name")
    args=p.parse_args()
    screen(args.mode,args.width,args.name)
