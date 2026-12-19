"""Closed-form playback projection with recording-level cross validation."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .integrity import sha
from .intent_select import logit

WORK=Path("runs/full-v097")
FOLDER=WORK/"waveform"
GROUPS=("train","real","val","history","room")


@dataclass
class Capture:
    x: np.ndarray
    y: np.ndarray
    active: np.ndarray
    original: np.ndarray
    double: np.ndarray
    call: np.ndarray
    barge: np.ndarray

    @property
    def folds(self):
        return np.asarray([int(c[:8],16)%5 for c in self.call])


def load(name):
    p=FOLDER/(name+".npz")
    meta=json.loads(p.with_suffix(".json").read_text())
    if meta["features"]!=sha(p) or any(sha(k)!=v for k,v in meta["code"].items()):
        raise ValueError("changed echo activation")
    with np.load(p) as f:
        return Capture(f["x"],f["y"]>.5,f["active"],f["echo"],f["kind"]=="double_talk",f["call"],f["barge"])


def signals(g):
    return np.column_stack([g.x,logit(g.original)])


def fit(groups,fold=None,*,real_mass=1.5,shrink=.15,cross=.0):
    inputs=[]; targets=[]; weights=[]
    for name in ("train","real"):
        g=groups[name]
        mask=g.active & (g.folds!=fold if name=="real" and fold is not None else True)
        x=signals(g)[mask]
        y=g.y[mask].astype(float)
        w=np.where(y>0,1./y.sum(),1./(1-y).sum())
        inputs.append(x);targets.append(y)
        weights.append(w*(real_mass if name=="real" else 1.))
    x,y,w=np.vstack(inputs),np.concatenate(targets),np.concatenate(weights)
    w/=w.sum()
    m=w@x
    scale=1./np.maximum(.001,np.sqrt(w@((x-m)**2)))
    z=np.clip((x-m)*scale,-3,3)
    d=z.shape[1]
    basis=np.column_stack([np.ones(len(z)),z,np.abs(z)])
    M=np.zeros((d,d))
    if not cross:
        reg=np.eye(basis.shape[1])*shrink
        reg[0,0]=0.
        params=np.linalg.solve((basis.T*w)@basis+reg,(basis.T*w)@y)
    else:
        # Solve in sample space, then fold the second-order terms into a
        # single symmetric matrix. No reference embeddings ship in the model.
        K=basis@basis.T+cross*np.square(z@z.T)/d
        alpha=np.linalg.solve(K+np.diag(shrink/w),y)
        M=(z.T*alpha)@z*cross/d
        params=basis.T@alpha
    return {k:np.asarray(v,"f") for k,v in dict(center=m,inverse=scale,linear=params[1:d+1],
                 absolute=params[d+1:],cross=M,bias=params[0]).items()}


def projection(g,params):
    z=np.clip((signals(g)-params["center"])*params["inverse"],-3,3)
    return z@params["linear"]+abs(z)@params["absolute"]+((z@params["cross"])*z).sum(1)+params["bias"]


def predictions(groups,**kwargs):
    params=fit(groups,**kwargs)
    result={n:projection(g,params) for n,g in groups.items()}
    for fold in range(5):
        g=groups["real"]
        ix=g.folds==fold
        v=projection(g,fit(groups,fold,**kwargs))
        result["real"][ix]=v[ix]
    return result


def count(g,p):
    echo=np.where(g.active,p,g.original>=.5)
    return [int(sum(g.y&echo)),int(sum(~g.y&echo)), int(sum(g.double&echo)),
            int(sum(g.y&~echo&(g.barge>=.5)))]


def screen():
    groups={n:load(n) for n in GROUPS}
    def scores(fire):
        return [count(groups[n],fire[n]) for n in GROUPS[1:]]
    print("base",scores({n:g.original>=.5 for n,g in groups.items()}))
    for cross in (0.,.2,1.):
        for shrink in (.025,.2,.75):
            z=predictions(groups,cross=cross,shrink=shrink)
            for cut in (.45,.5,.55,.6,.65,.7,.75):
                fire={n:((z[n]>=cut)|(g.original==1)) for n,g in groups.items()}
                print(cross,shrink,cut,scores(fire),flush=True)


if __name__=="__main__":
    screen()
