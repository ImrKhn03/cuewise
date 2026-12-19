"""Compare moving-room echo fits, holding out entire device groups."""
from dataclasses import replace
from itertools import product
import argparse
import json
import time

import numpy as np

from . import wide_echo_residual as P,wide_motion as M
from .integrity import sha
import wide_motion_cache as cache

W,S,E,C=P.V,P.S,P.E,P.C
OUT=W.OUTPUT
FITS=(.4,1.,3.)


def augment(name,g):
    # Place the additional columns after the old features. The prior is
    # appended to this matrix in E.signals, as in the original graph.
    return replace(g,x=np.column_stack((g.x,cache.read(name,g))))


def batch():
    return {k:augment(k,g) for k,g in W.batch().items()}


def coordinates(parent,center,inverse):
    d=len(parent["center"])
    n=len(center)
    if n!=d+M.WIDTH or len(inverse)!=n:
        raise ValueError("wrong size")
    ids=np.r_[:d-1,n-1]
    old=dict(center=center.astype("f"),inverse=inverse.astype("f"),
             cross=np.zeros((n,n),"f"),linear=np.zeros(n,"f"),absolute=np.zeros(n,"f"),
             bias=parent["bias"].copy())
    for k in ("linear","absolute","center","inverse"):
        old[k][ids]=parent[k]
    old["cross"][np.ix_(ids,ids)]=parent["cross"]
    return old


def centered(groups,skip,parent,fit):
    _,_,_,center,inverse=W.capture(groups,skip,fit["mass"],.5,fit["negative"])
    old=coordinates(parent,center,inverse)
    prepared=P.observations(groups,skip,old,fit["mass"],fit["negative"],fit["mode"])
    return old,W.covariance(prepared,fit["dimensions"])


def project(groups,parent,fit,specs):
    tables=[{} for _ in specs]
    for skip in (*W.FOLDS,()):
        old,stats=centered(groups,skip,parent,fit)
        for v,arg in zip(tables,specs,strict=True):
            weights=W.solve(stats,**arg)
            for k in (["device"+str(i) for i in skip] if skip else C.SET):
                v[k]=E.projection(groups[k],weights)
    return tables


def build(groups,record):
    parent,_=S.read()
    base,fit=centered(groups,(),parent,record["fit"])
    params=P.combine(base,W.solve(fit,**record["solve"]),record["alpha"])
    settings=record["settings"]
    for k in C.SET:
        g=groups[k]
        if E.count(g,C.predict(g,params,**settings)>=.5)!=record["counts"][k]:
            raise ValueError("incorrect moving-echo development replay "+k)
    return params,settings


def run(name,full):
    start=time.monotonic()
    normal=W.batch()
    groups={k:augment(k,g) for k,g in normal.items()}
    parent,config=S.read()
    previous=W.get_counts(normal,parent,config)
    baseline={k:E.projection(normal[k],parent) for k in W.CHECK}
    ts=np.arange(580,851,2)/1000.
    print("parent",previous,flush=True)
    specs=[dict(shrink=r,cross=c) for r,c in product((.003,.015,.06,.22),(.5,5.))]
    rows=[]
    for mode,dimensions,mass,negative in product(("square","margin","weighted"),(12,32,48) if full else (12,32),
                                                  FITS if full else (.8,2.),(1.,1.8) if full else (1.3,)):
        fit=dict(dimensions=dimensions,mass=mass,mode=mode,negative=negative)
        tables=project(groups,parent,fit,specs)
        items=[]
        for spec,table in zip(specs,tables,strict=True):
            result=P.select(groups,previous,baseline,table,ts)
            if result:
                items.append(dict(**result,fit=fit,solve=spec))
        rows.extend(items)
        best=max(items,key=lambda v:v["score"],default={})
        print(fit,len(items),{k:best[k] for k in ("hits","false","worst","peak","penalty") if best},
              round(time.monotonic()-start,1),flush=True)
    summary=dict(code=sha(__file__),base=sha(W.__file__),residual=sha(P.__file__),motion=sha(M.__file__),
                 parent=sha(S.PATH),plan=sha(W.PLAN),sizes={k:int(groups[k].y.sum()) for k in W.CHECK},
                 before=previous,choices=sorted(rows,key=lambda t:-t["score"]))
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".json")).open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    if rows:
        best=summary["choices"][0]
        print(best)
        build(groups,best)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--full",action="store_true")
    a=p.parse_args()
    run(a.name,a.full)
