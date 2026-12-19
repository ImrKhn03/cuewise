"""Calibrate a residual in the v0.9.7 echo basis without altering the feature extractor."""
from itertools import product
import argparse
import json
import time
import numpy as np

from . import wide_echo as V
from .integrity import sha

S,C,E=V.S,V.C,V.E
FIT=("linear","absolute","cross","bias")


def observations(groups,skip,anchor,mass,negative,mode):
    a=dict(anchor)
    z,y,w,center,inverse=V.capture(groups,skip,mass,.5,negative)
    # Obtain the signals directly. Re-inverting the clipped data loses the tails.
    x=np.vstack([E.signals(groups[k])[groups[k].active] for k in (
        "train","field",*("device"+str(i) for i in V.NAMES if i not in skip))])
    z=np.clip((x-a["center"])*a["inverse"],-3.,3.).astype("d")
    m=z@a["linear"]+abs(z)@a["absolute"]+((z@a["cross"])*z).sum(1)+a["bias"]
    if mode=="weighted":
        # More pressure on close negatives and under-scored playback.
        w*=1+3*np.where(y,m<.82,m>.48)
        w/=w.sum()
    elif mode=="margin":
        target=np.where(y,np.maximum(m,.94),np.minimum(m,.32))
        return z,target-m,w,a["center"],a["inverse"]
    elif mode!="square":
        raise ValueError("unknown residual")
    return z,y.astype("d")-m,w,a["center"],a["inverse"]


def residual(groups,skip,anchor,fit):
    values=observations(groups,skip,anchor,fit["mass"],fit["negative"],fit["mode"])
    return V.covariance(values,fit["dimensions"])


def project(groups,anchor,fit,specs):
    tables=[{} for _ in specs]
    for skip in (*V.FOLDS,()):
        stats=residual(groups,skip,anchor,fit)
        for v,arg in zip(tables,specs,strict=True):
            weights=V.solve(stats,**arg)
            for k in (["device"+str(i) for i in skip] if skip else C.SET):
                v[k]=E.projection(groups[k],weights)
    return tables


def combine(anchor,diff,amount):
    if not np.isfinite(amount) or amount<=0:
        raise ValueError("expected a positive correction")
    result={k:v.copy() for k,v in anchor.items()}
    for k in ("center","inverse"):
        if not np.array_equal(diff[k],anchor[k]):
            raise ValueError("coordinate system changed")
    for k in FIT:
        result[k]=np.asarray(anchor[k].astype("d")+diff[k]*amount,"f")
    return result


def select(groups,past,baseline,delta,ts):
    choices=[]
    for alpha in (.12,.25,.45,.7,1.):
        values={k:baseline[k]+alpha*delta[k] for k in baseline}
        for blend in (.01,.015,.02):
            counts=V.summarize(groups,values,blend,ts)
            devices=[k for k in V.CHECK if k.startswith("device")]
            h=np.stack([counts[k] for k in devices])
            totals=np.array([groups[k].y.sum() for k in devices])[:,None]
            prev=np.array([past[k] for k in devices])
            x=h[:,0].sum(0)
            f=h[:,1].sum(0)
            least=(h[:,0]/totals).min(0)
            most=(h[:,1]/totals).max(0)
            ok=(x>=prev[:,0].sum())&(f<=prev[:,1].sum())&(most<=.01)
            ok&=(x>prev[:,0].sum())|(f<prev[:,1].sum())
            ok&=(h[:,3].sum(0)<=prev[:,3].sum())&(least>=(prev[:,0]/totals[:,0]).min())
            penalty=np.maximum(0,prev[:,0,None]-h[:,0]).sum(0)
            penalty+=np.maximum(0,h[:,1]-prev[:,1,None]).sum(0)*4
            for k in C.SET:
                b=past[k]
                a=counts[k]
                ok&=(a[0]>=b[0])&(a[1]<=b[1])&(a[2]<=b[2])&(a[3]<=b[3])
            good=np.flatnonzero(ok)
            if not len(good):
                continue
            real=counts["real"]
            stable=np.minimum(good-good[0],good[-1]-good)
            gain=x-5*f+least*430-most*450+real[0]-3*real[1]-penalty*1.5+.17*(
                counts["history"][0]+counts["val"][0]+counts["room"][0])
            j=good[(gain[good]+np.minimum(4,stable)*.5).argmax()]
            choices.append(dict(alpha=alpha,score=float(gain[j]),worst=float(least[j]),
                peak=float(most[j]),hits=int(x[j]),false=int(f[j]),penalty=int(penalty[j]),
                settings=dict(blend=blend,cut=float(ts[j]),slope=12.,low=0.,high=1.),
                counts={k:v[:,j].tolist() for k,v in counts.items()}))
    return max(choices,key=lambda v:v["score"],default=None)


def build(groups,record):
    parent,_=S.read()
    fit=residual(groups,(),parent,record["fit"])
    params=combine(parent,V.solve(fit,**record["solve"]),record["alpha"])
    settings=record["settings"]
    for k in C.SET:
        g=groups[k]
        if E.count(g,C.predict(g,params,**settings)>=.5)!=record["counts"][k]:
            raise ValueError("incorrect development replay "+k)
    return params,settings


def run(name):
    t=time.monotonic()
    groups=V.batch()
    anchor,config=S.read()
    previous=V.get_counts(groups,anchor,config)
    base={k:E.projection(groups[k],anchor) for k in V.CHECK}
    ts=np.arange(630,811,2)/1000.
    print("parent",previous,flush=True)
    specs=[dict(shrink=r,cross=c) for r,c in product((.008,.04,.2),(.75,6.))]
    rows=[]
    for mode,dimensions,mass,negative in product(("square","margin","weighted"),(12,30),(.8,2.5),(1.4,)):
        fit=dict(mode=mode,dimensions=dimensions,mass=mass,negative=negative)
        tables=project(groups,anchor,fit,specs)
        options=[]
        for spec,table in zip(specs,tables,strict=True):
            trial=select(groups,previous,base,table,ts)
            if trial:
                options.append(dict(**trial,fit=fit,solve=spec))
        best=max(options,key=lambda v:v["score"],default={})
        rows.extend(options)
        print(fit,len(options),{k:best[k] for k in ("hits","false","worst","peak","penalty") if best},
              round(time.monotonic()-t,2),flush=True)
    summary=dict(code=sha(__file__),base=sha(V.__file__),parent=sha(S.PATH),plan=sha(V.PLAN),
                 sizes={k:int(groups[k].y.sum()) for k in V.CHECK},
                 before=previous,choices=sorted(rows,key=lambda t:-t["score"]))
    V.OUTPUT.mkdir(exist_ok=True)
    with (V.OUTPUT/(name+".json")).open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    if rows:
        best=summary["choices"][0]
        print(best)
        build(groups,best)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    run(p.parse_args().name)
