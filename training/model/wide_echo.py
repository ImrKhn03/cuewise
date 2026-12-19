"""Direct playback filter edits on disjoint microphone / speaker pairs.

Fit synthetic mixtures plus earlier development captures and four of six new
development shards. Each new device is scored only by weights fitted while its
pair of shards was excluded. No confirmation call can enter these solves.
"""
from itertools import product
import argparse
import json
import time

import numpy as np

from . import context_fit as C,echo_select as S,echo_program as E
from .integrity import sha
from wide_echo_cache import FOLDER,inputs,NAMES
from wide_sources import PLAN,WORK

OUTPUT=WORK/"echo"
FOLDS=((0,1),(2,3),(4,5))
CHECK=(*C.SET,*("device"+str(i) for i in NAMES))
FIELDS=("blend","cut","slope","low","high")


def read_shards():
    seen=set()
    for i in NAMES:
        path=FOLDER/f"{i}.npz"
        meta=json.loads(path.with_suffix(".json").read_text())
        if meta["features"]!=sha(path) or meta["inputs"]!=inputs(i):
            raise ValueError("changed device evidence")
        with np.load(path,allow_pickle=False) as f:
            g=E.Capture(f["x"],f["y"],f["active"],f["original"],~f["y"],f["call"],f["barge"])
            if (g.x.shape!=(2*meta["pairs"],133) or not np.isfinite(g.x).all()
                    or not np.all(g.y[::2]&g.double[1::2]) or not g.active.all()
                    or not np.array_equal(g.call[::2],g.call[1::2])
                    or not np.array_equal(f["id"][::2],f["id"][1::2])
                    or len(set(f["id"]))!=meta["pairs"] or seen.intersection(g.call)):
                raise ValueError("invalid device pairs")
            seen.update(g.call)
            yield "device"+str(i),g


def batch():
    data={**C.all_data(),**dict(read_shards())}
    if (tuple(sorted(i for group in FOLDS for i in group))!=NAMES
            or set().union(*(set(data["device"+str(i)].call) for i in NAMES))
                .intersection(set(data["field"].call)|set(data["real"].call))):
        raise ValueError("device leakage")
    return data


def capture(data,skip=(),mass=.7,balance=.5,negative=1.):
    # Equal contribution by class, partially balance by device. Retain
    # synthetic positives and non-echo controls in every solve.
    if min(mass,negative)<=0 or not (0.<=balance<=1.) or (skip and tuple(skip) not in FOLDS):
        raise ValueError("invalid fit protocol")
    parts=[]
    for name in ("train","field",*("device"+str(i) for i in NAMES if i not in skip)):
        g=data[name]
        y=g.y[g.active]
        w=np.ones(len(y))
        if name!="train":
            _,key,count=np.unique(g.call[g.active],return_inverse=True,return_counts=True)
            w/=np.power(count[key],balance)
        for sel in (y,~y):
            if not sel.any():
                raise ValueError("missing class "+name)
            w[sel]/=w[sel].sum()
        w[~y]*=negative
        # Keep a similar overall mass for both device sources.
        wt=1. if name=="train" else mass*(.45 if name=="field" else .55/(len(NAMES)-len(skip)))
        parts.append((E.signals(g)[g.active],y,w*wt))
    x=np.vstack([v[0] for v in parts]).astype("d")
    y=np.concatenate([v[1] for v in parts])
    w=np.concatenate([v[2] for v in parts])
    w/=w.sum()
    center=w@x
    inverse=1./np.maximum(.001,np.sqrt(w@(x-center)**2))
    z=np.clip((x-center)*inverse,-3.,3.)
    return z,y,w,center,inverse


def covariance(prepared,dimensions):
    z,y,w,center,inverse=prepared
    d=z.shape[1]
    if not 0<=dimensions<=d:
        raise ValueError("invalid projection rank")
    # Principal components are only used at compile time. The final symmetric
    # matrix is expressed in the original acoustic coordinates.
    _,axis=np.linalg.eigh((z.T*w)@z)
    axis=axis[:,::-1][:,:dimensions]
    i,j=np.triu_indices(dimensions)
    q=z@axis
    pair=q[:,i]*q[:,j]*np.sqrt(np.where(i==j,1.,2.)/d)
    block=np.column_stack((z,abs(z),pair))
    mean=w@block
    block-=mean
    return (block.T*w)@block,block.T@(w*y),center,inverse,mean,float(w@y),axis


def solve(stats,shrink=.01,cross=4.):
    cov,rhs,center,inverse,mean,base,axis=stats
    d=len(center)
    if shrink<=0 or cross<=0 or not np.isfinite([shrink,cross]).all():
        raise ValueError("invalid regularization")
    penalty=np.where(np.arange(len(rhs))<2*d,shrink,shrink/cross)
    mat=cov.copy()
    mat.flat[::len(mat)+1]+=penalty
    beta=np.linalg.solve(mat,rhs)
    reduced=np.zeros((axis.shape[1],axis.shape[1]))
    i,j=np.triu_indices(len(reduced))
    reduced[i,j]=beta[2*d:]*np.sqrt(np.where(i==j,1.,2.)/d)
    mix=axis@((reduced+reduced.T)*.5)@axis.T
    return {k:np.asarray(v,"f") for k,v in dict(center=center,inverse=inverse,linear=beta[:d],
            absolute=beta[d:2*d],cross=mix,bias=base-mean@beta).items()}


def cut_scores(g,raw,blend):
    return np.where(g.active&(g.original>=0)&(g.original<1),raw+blend*E.logit(g.original),
                    np.where(g.original>=.5,2.,-2.))


def summarize(groups,values,blend,ts):
    return {k:np.asarray(C.checks(groups[k],cut_scores(groups[k],raw,blend),ts)) for k,raw in values.items()}


def get_counts(data,params,settings):
    return {k:E.count(data[k],C.predict(data[k],params,**settings)>=.5) for k in CHECK}


def choose(data,values,previous):
    ts=np.arange(560,901,2)/1000.
    trials=[]
    devices=[k for k in CHECK if k.startswith("device")]
    total=np.array([data[k].y.sum() for k in devices])[:,None]
    before=np.array([previous[k] for k in devices])
    for blend in (0.,.0075,.015,.025,.04):
        counts=summarize(data,values,blend,ts)
        real=counts["real"]
        # Existing development checks, before independent testing. Compare
        # new devices on aggregate, including the worst shard by recall.
        eligible=(real[0]>=previous["real"][0])&(real[1]<=previous["real"][1])&(real[3]<=previous["real"][3])
        for k in ("val","history","room"):
            a=counts[k]
            b=previous[k]
            eligible&=(a[0]>=b[0])&(a[1]<=b[1])&(a[2]<=b[2])&(a[3]<=b[3])
        rates=np.stack([counts[k] for k in devices])
        hit=rates[:,0]
        false=rates[:,1]
        t=hit.sum(0)
        f=false.sum(0)
        worst=(hit/total).min(0)
        peak=(false/total).max(0)
        eligible&=(t>before[:,0].sum())&(f<=before[:,1].sum())&(peak<=.01)
        eligible&=(rates[:,3].sum(0)<=before[:,3].sum())&(worst>=(before[:,0]/total[:,0]).min())
        ids=np.flatnonzero(eligible)
        if not len(ids):
            continue
        # Reward a margin at the worst shard and a stable choice of operating point.
        stability=np.minimum(ids-ids[0],ids[-1]-ids)
        score=t-5*f+320*worst+300*np.minimum(.8,worst)-400*peak+real[0]-3*real[1]+.2*(
            counts["history"][0]+counts["val"][0]+counts["room"][0])
        j=ids[(score[ids]+np.minimum(4,stability)*.8).argmax()]
        trials.append(dict(score=float(score[j]),worst=float(worst[j]),peak=float(peak[j]),
            hits=int(t[j]),false=int(f[j]),settings=dict(blend=blend,cut=float(ts[j]),slope=12.,low=0.,high=1.),
            counts={k:v[:,j].tolist() for k,v in counts.items()}))
    return max(trials,key=lambda t:t["score"],default=None)


def projected(data,fit,specs):
    tables=[{} for _ in specs]
    for skip in (*FOLDS,()):
        stats=covariance(capture(data,skip,fit["mass"],fit["balance"],fit["negative"]),fit["dimensions"])
        for v,arg in zip(tables,specs,strict=True):
            weights=solve(stats,**arg)
            for k in (["device"+str(i) for i in skip] if skip else C.SET):
                v[k]=E.projection(data[k],weights)
    return tables


def run(name,full=False):
    start=time.monotonic()
    data=batch()
    parent=get_counts(data,*S.read())
    print("parent",parent,flush=True)
    rows=[]
    rates=(.004,.012,.035,.09) if full else (.006,.02,.06)
    specs=[dict(shrink=r,cross=c) for r,c in product(rates,(.5,3.,12.))]
    for dimensions,mass,balance,negative in product((12,28,42) if full else (14,30),
            (.4,.8,1.6,3.) if full else (.4,1.,2.5),(.5,), (1.,1.8) if full else (1.,)):
        fit=dict(dimensions=dimensions,mass=mass,balance=balance,negative=negative)
        tables=projected(data,fit,specs)
        options=[]
        for spec,table in zip(specs,tables,strict=True):
            trial=choose(data,table,parent)
            if trial is not None:
                options.append(dict(**trial,fit=fit,solve=spec))
        rows.extend(options)
        best=max(options,key=lambda t:t["score"],default={})
        print(fit,len(options),{k:best[k] for k in ("hits","false","worst","peak") if best},
              round(time.monotonic()-start,2),flush=True)
    OUTPUT.mkdir(exist_ok=True)
    summary=dict(code=sha(__file__),plan=sha(PLAN),sizes={k:int(data[k].y.sum()) for k in CHECK},
                 parent=parent,choices=sorted(rows,key=lambda t:-t["score"]))
    with (OUTPUT/(name+".json")).open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--full",action="store_true")
    a=p.parse_args()
    run(a.name,a.full)
