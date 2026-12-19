"""Closed-form acoustic discriminant for the optional streaming playback mode."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .integrity import sha

WORK=Path("runs/full-v097")
FOLDER=WORK/"room"


@dataclass
class Observations:
    index: np.ndarray
    frames: np.ndarray

    def __post_init__(self):
        sizes=self.index[:,6].astype(int)
        self.offsets=np.r_[0,sizes.cumsum()]
        self.ids=np.repeat(np.arange(len(sizes)),sizes)
        self.clock=self.frames[:,0]
        self.relative=self.clock-self.index[:,4].astype(float)[self.ids]/16
        self.duration=self.index[:,5].astype(float)[self.ids]
        self.holdout=np.array([int(s[:6],16)%5==0 for s in self.index[:,1]])
        self.y=self.index[:,2]=="take"
        self.mic=self.frames[:,1]
        self.x=self.frames[:,4:]


def read(groups=None):
    record=json.loads((FOLDER/"dev.json").read_text())
    if any(sha(k)!=v for k,v in record["code"].items()):
        raise ValueError("changed acoustic features or manifest")
    result={}
    for name,d in record["sources"].items():
        if groups and name not in groups:
            continue
        path=FOLDER/(name+".npz")
        if sha(path)!=d:
            raise ValueError("changed observations")
        with np.load(path,allow_pickle=False) as f:
            result[name]=Observations(f["index"],f["values"])
    return result


def examples(groups,validate):
    x=[];y=[];weight=[]
    for name,g in groups.items():
        if name=="double":
            continue
        mask=(g.mic>=.35)
        if validate:
            mask&=~g.holdout[g.ids]
        if name in ("pure","echo"):
            pos=np.zeros(len(mask),bool)
            neg=mask
        else:
            pos=mask&(g.relative>=80)&(g.relative<=np.minimum(g.duration,600))
            neg=mask&(g.relative<-55)&(g.relative>=-340)
            if name=="dry":
                neg[:]=False
        for label,s in enumerate((neg,pos)):
            if s.sum()==0:
                continue
            x.append(g.x[s])
            y.append(np.full(s.sum(),label,dtype=float))
            # Equalize long recordings and frequent sources.
            mass={(0,"pure"):2.,(0,"echo"):1.,(1,"dry"):.75,(1,"device"):1.5}.get((label,name),1.)
            weight.append(np.full(s.sum(),mass/s.sum()))
    return np.vstack(x).astype(float),np.concatenate(y),np.concatenate(weight)


def basis(z,order):
    if order==1:
        return np.c_[np.ones(len(z)),z,np.abs(z)]
    i,j=np.triu_indices(z.shape[1])
    return np.c_[np.ones(len(z)),z,np.abs(z),z[:,i]*z[:,j]]


def solve(x,y,weight,reg=.01,order=2):
    """The normal equation writes a single quadratic score in 33 acoustic features."""
    weight=weight/weight.sum()
    center=weight@x
    inverse=1/np.maximum(.01,np.sqrt(weight@((x-center)**2)))
    z=np.clip((x-center)*inverse,-3,3)
    a=basis(z,order)
    lhs=a.T@(weight[:,None]*a)
    rhs=a.T@(weight*y)
    diag=np.eye(len(lhs))*reg
    diag[0,0]=0.
    w=np.linalg.solve(lhs+diag,rhs)
    k=z.shape[1]
    matrix=np.zeros((k,k))
    if order==2:
        matrix[np.triu_indices(k)]=w[1+2*k:]
    return {k:np.asarray(v,dtype="f") for k,v in dict(center=center,inverse=inverse,bias=w[0],
              linear=w[1:1+k],absolute=w[1+k:1+2*k],cross=matrix).items()}


def evaluate(x,w):
    z=np.clip((x-w["center"])*w["inverse"],-3,3)
    return ((z@w["cross"])*z).sum(-1)+z@w["linear"]+np.abs(z)@w["absolute"]+w["bias"]


def starts(g,p,on=2,off=3):
    h=p>=.5
    l=p<.35
    high=h.copy()
    low=l.copy()
    for i in range(1,on):
        high[i:]&=h[:-i]&(g.ids[i:]==g.ids[:-i])
        high[:i]=False
    for i in range(1,off):
        low[i:]&=l[:-i]&(g.ids[i:]==g.ids[:-i])
        low[:i]=False
    index=np.flatnonzero(high)
    if len(index):
        prior_low=low.cumsum()[index]
        index=index[np.r_[True,(np.diff(g.ids[index])!=0)|(np.diff(prior_low)!=0)]]
    return index


def counts(g,index,hold=False):
    hit=np.zeros(len(g.index),bool)
    earlier=np.zeros_like(hit)
    valid=np.ones_like(hit) if not hold else g.holdout
    sel=valid[g.ids[index]]
    index=index[sel]
    ids,t=g.ids[index],g.relative[index]
    hit[ids[(t>=-100)&(t<=250)]]=True
    earlier[ids[t<-100]]=True
    return np.asarray([len(index),sum(earlier),sum(hit),sum(hit&g.y),sum(hit&~earlier)])


def screen():
    groups=read()
    print("columns are starts, early, onsets, take onsets, clean onsets")
    print("counts for held out development calls", {name:int(sum(g.holdout)) for name,g in groups.items()})
    for name,g in groups.items():
        print("legacy",name,counts(g,starts(g,g.frames[:,2]),True),counts(g,starts(g,g.frames[:,3]),True))
    x,y,weight=examples(groups,True)
    for order in (1,2):
        for reg in (.0005,.005,.05):
            w=solve(x,y,weight,reg,order)
            results={name:evaluate(g.x,w) for name,g in groups.items()}
            for threshold in (.25,.35,.45,.55,.65,.75,.85):
                summary=[]
                for name,g in groups.items():
                    if name=="double":
                        continue
                    index=starts(g,np.where(results[name]>=threshold,g.mic,0))
                    c=counts(g,index,True)
                    summary.append(f"{name} "+("/".join(map(str,c[1:])) if name not in ("pure","echo") else str(c[0])))
                print(order,reg,threshold," ".join(summary),flush=True)


if __name__=="__main__":
    screen()
