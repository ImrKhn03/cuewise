"""Program a language projection on the frozen encoder. No parameter updates by gradient."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .integrity import sha
from regional_sources import CODES, LANG, WORK, INDIA, EUROPE

BASE=Path("runs/full-v096/candidate/cuewise-full.onnx")
FOLDER=WORK/"language"
ORIGINAL=len(LANG)
C=len(CODES)
ENG=list(CODES).index("eng")
HIN=list(CODES).index("hin")
REGIONS={"english":[ENG],"indic":[list(CODES).index(k) for k in INDIA],
         "europe":[list(CODES).index(k) for k in EUROPE]}


@dataclass
class Examples:
    x: np.ndarray
    logits: np.ndarray
    y: np.ndarray
    kind: np.ndarray
    valid: np.ndarray
    origin: np.ndarray

    def select(self,mask):
        return Examples(*(v[mask] for v in (self.x,self.logits,self.y,self.kind,self.valid,self.origin)))


def data(features,sources=("anchors","protect","dev","calibrate","regional","indic")):
    examples=[]
    seen=[set(),set()]
    for name in sources:
        path=FOLDER/(name+".npz")
        record=json.loads(path.with_suffix(".json").read_text())
        if (sha(path)!=record["features"] or record["base"]!=sha(BASE)
                or record["code"] not in {sha("eval/language_dev.py"),sha("eval/region_dev.py")}):
            raise ValueError("stale activations "+name)
        with np.load(path,allow_pickle=False) as f:
            y,kind=f["y"],f["kind"]
            valid=f["group"]=="dev" if "group" in f else np.full(len(y),name in ("protect","dev"))
            for i in (0,1):
                seen[i].update(f["hash"][valid==bool(i)])
            x=np.concatenate([f[f"x{i}"] for i in features],axis=1)
            examples.append(Examples(x,f["x0"],y,kind,valid,np.full(len(y),name)))
    if seen[0]&seen[1]:
        raise ValueError("overlap in language development split")
    return Examples(*(np.concatenate([getattr(e,k) for e in examples]) for k in Examples.__annotations__))


def covariance(d,factors,include_validation=False):
    # Accumulate a regularized readout in chunks. The only learned directions
    # are the mean differences of the existing representations, whitened by
    # the global second moment. A row never has access to another clip at runtime.
    w=np.ones(len(d.x))
    for name,scale in factors.items():
        w[d.kind==name]=scale
    w[d.origin=="protect"]=0.
    if not include_validation:
        w[d.valid]=0.
    total=np.sum(w)
    w/=total
    m=np.zeros(d.x.shape[1])
    cov=np.zeros((len(m),len(m)))
    cross=np.zeros((len(m),C))
    base=np.zeros(C)
    for i in range(0,len(w),1024):
        s=slice(i,i+1024)
        if not np.any(w[s]):
            continue
        x=d.x[s].astype("d")
        t=np.eye(C)[d.y[s]]
        m+=w[s]@x
        base+=w[s]@t
        weighted=x.T*w[s]
        cov+=weighted@x
        cross+=weighted@t
    cov-=np.outer(m,m)
    cross-=np.outer(m,base)
    scale=np.maximum(np.sqrt(np.maximum(np.diag(cov),0)),.005)
    return m,cov/scale[:,None]/scale,cross/scale[:,None],scale,base


def project(stats,reg):
    m,cov,cross,scale,base=stats
    weights=np.linalg.solve(cov+np.eye(len(m))*reg,cross)/scale[:,None]
    return weights.astype("f"),(base-m@weights).astype("f")


def prob(z):
    y=np.exp(z-z.max(1,keepdims=True))
    return y/y.sum(1,keepdims=True)


def report(d,raw):
    arg=raw.argmax(1)
    scores=prob(raw)
    result={}
    for kind in ("long","medium","smart","script","phone","regional","domain"):
        for group,ids in (REGIONS.items() if kind not in ("smart","script") else (("eng",[ENG]),("hin",[HIN]))):
            ix=(d.kind==kind)&np.isin(d.y,ids)
            if ix.any():
                result[kind+"_"+group]=(int((arg[ix]==d.y[ix]).sum()),int(ix.sum()))
        ix=d.kind==kind
        if ix.any():
            result[kind]=(int((arg[ix]==d.y[ix]).sum()),int(ix.sum()))
    return result


def legacy(d):
    return np.pad(d.logits,((0,0),(0,C-ORIGINAL)),constant_values=-1000)


def screen(include_phone):
    for features in [(1,), (1,2,3),(1,2,3,5,7),(1,2,3,4,5,6),(1,2,3,5,7,9,11)]:
        args={} if include_phone else {"sources":("anchors","protect","dev","calibrate","regional")}
        d=data(features,**args)
        val=d.select(d.valid)
        if features==(1,):
            print("prior",report(val,legacy(val)),flush=True)
        for adjust in (1.,.25):
            stats=covariance(d,dict(long=1.,medium=1.,short=.75,anchor=adjust,phone=adjust))
            for reg in (.02,.1,.35,1.,4.):
                a,b=project(stats,reg)
                q=val.x@a+b
                short=val.kind=="smart"
                r=report(val,q)
                print(features,adjust,reg,{k:v[0] for k,v in r.items() if k in ("long","medium","long_indic","long_europe","smart_eng","smart_hin","script","phone")},flush=True)
        del d


if __name__=="__main__":
    import sys
    screen("--phone" in sys.argv)
