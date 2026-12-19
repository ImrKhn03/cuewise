"""Measure the Indic Smart Turn classifier in the donor and Cuewise feature bases.

The frozen donor is used only during development. Fold the paired ridge map
into its first classifier matrix. The caller can opt into this profile in the
same eight-second model, independently of the language shortlist.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper as nh
from .integrity import sha
from .regional import CODES, BASE, WORK, FOLDER
from .intent_select import logit
from .intent_transport import roc
from regional_sources import PHONE, DATA

DONOR=Path.home()/".cache/cuewise/outside/adimyth_indic-smart-turn/indic-smart-turn-tiny-fp32.onnx"
DONOR_SHA="4b46c144a7f290388087112934d685460a2afa0b767a5fa5e0a621b6313bd904"
ORIGIN="adimyth/indic-smart-turn@d5878b3ce4d5287c9811943a0b362d3533f85dea"
CACHE=WORK/"indic"
SMART=Path.home()/".cache/cuewise/smart-turn-v3.2.onnx"
PRESET=((1,), (1,3), (1,3,5), (1,3,5,7,9,11), (1,2,3,4,5,6),
        (1,13,14), (1,13,15,17), (1,3,5,13,14,15,16), (1,2,3,4,5,6,7,8,9,11))


def donor():
    if sha(DONOR)!=DONOR_SHA:
        raise ValueError("unexpected donor")
    m=onnx.load(DONOR,load_external_data=False)
    params={v.name.removeprefix("inner.classifier."):nh.to_array(v).astype("f")
            for v in m.graph.initializer if v.name.startswith("inner.classifier.")}
    if len(params)!=8 or params["0.weight"].shape!=(256,384):
        raise ValueError("changed classifier")
    return params


def readout(x,params):
    from math import erf
    def layer(u,i):
        return u@params[f"{i}.weight"].T+params[f"{i}.bias"]
    def gelu(u):
        return .5*u*(1.+np.vectorize(erf,otypes=[np.float32])(u/np.sqrt(2.)))
    v=layer(x,0)
    z=(v-v.mean(1,keepdims=True))/np.sqrt(v.var(1,keepdims=True)+1e-5)
    return layer(gelu(layer(gelu(z*params["1.weight"]+params["1.bias"]),4)),6).reshape(-1)


@dataclass
class Samples:
    values: dict
    pool: np.ndarray
    target: np.ndarray
    labels: np.ndarray
    valid: np.ndarray
    languages: np.ndarray
    voice: np.ndarray
    original: np.ndarray
    reference: np.ndarray


def load():
    path=FOLDER/"indic.npz"
    info=json.loads((CACHE/"transfer.json").read_text())
    if (info["donor"]!=sha(DONOR) or info["reference"]!=sha(SMART) or info["host"]!=sha(path)
            or info["features"]!=sha(CACHE/"transfer.npz") or info["code"]!=sha("eval/indic_transfer.py")
            or json.loads(path.with_suffix(".json").read_text())["base"]!=sha(BASE)):
        raise ValueError("unknown phone activations")
    with np.load(CACHE/"transfer.npz") as t,np.load(path) as h,np.load(CACHE/"masked.npz") as m:
        features={i:[h[f"x{i}"] if i<13 else m[f"x{i}"]] for i in range(1,19)}
        summary=[(t["pool"],t["score"],h["endpoint"],h["group"]=="dev",h["y"],h["voice"],h["side"].T)]
        smart=t["reference"][summary[0][3]]
        seen=set(h["hash"])
    held={r["voice"] for r in json.loads((DATA/"indic-check.json").read_text())["entries"]}
    for code in PHONE:
        p=CACHE/(code+".npz")
        meta=json.loads(p.with_suffix(".json").read_text())
        if (meta["features"]!=sha(p) or info["donor"]!=meta["donor"] or info["host"]!=meta["host"]
                or info["code"]!=meta["code"]):
            raise ValueError("stale phone activations")
        with np.load(p) as r:
            n=len(r["hash"])
            if len(set(r["hash"]))!=n or set(r["hash"])&seen:
                raise ValueError("repeated phone clip")
            seen.update(r["hash"])
            for i in features:
                features[i].append(r[f"x{i}"])
            summary.append((r["pool"],r["score"],r["endpoint"],np.zeros(n,bool),
                            np.full(n,list(CODES).index(code)),r["voice"],r["side"]))
    pool,targets,y,v,lang,voice,old=map(np.concatenate,zip(*summary))
    if (held&set(voice) or set(voice[v])&set(voice[~v])
            or any((int(s[:6],16)%5==0)!=dev for s,dev in zip(voice,v))):
        raise ValueError("phone speaker split changed")
    for i in features:
        features[i]=np.concatenate(features[i]).astype("f",copy=False)
    return Samples(features,pool,targets,y.astype(bool),v,lang,voice,old,smart)


def moments(data,features,equalize=False):
    fit=~data.valid
    codes=data.languages[fit]
    w=np.ones(len(codes))
    if equalize:
        voices,idx,n=np.unique(data.voice[fit],return_counts=True,return_inverse=True)
        w=1/np.sqrt(n[idx])
        for k in np.unique(codes):
            w[codes==k]/=w[codes==k].sum()
    w/=w.sum()
    out=np.column_stack([data.pool,logit(data.target),data.labels*1.0])
    d=sum(data.values[k].shape[1] for k in features)
    cov=np.zeros((d,d))
    cross=np.zeros((d,out.shape[1]))
    mean=np.zeros(d)
    base=w@out[fit]
    ids=np.flatnonzero(fit)
    for j in range(0,len(w),1024):
        ii=ids[j:j+1024]
        x=np.column_stack([data.values[k][ii] for k in features]).astype("d")
        u=x.T*w[j:j+1024]
        mean+=x.T@w[j:j+1024]
        cross+=u@out[ii]
        cov+=u@x
    cov-=np.outer(mean,mean)
    cross-=np.outer(mean,base)
    dev=np.column_stack([data.values[k][data.valid] for k in features])
    scale=np.maximum(.001,np.sqrt(np.maximum(0.,cov.diagonal())))
    return mean,cov/scale[:,None]/scale,cross/scale[:,None],scale,base,dev


def fold(stats,reg,original):
    m,cov,cross,scale,base,x=stats
    w=np.linalg.solve(cov+np.eye(len(m))*reg,cross)/scale[:,None]
    bias=base-m@w
    # Replace the first donor matrix by the composition of the paired
    # coordinate map and the actual donor projection. Later weights are copies.
    params=original.copy()
    params["0.weight"]=(original["0.weight"]@w[:,:384].T).astype("f")
    params["0.bias"]=(original["0.bias"]+original["0.weight"]@bias[:384]).astype("f")
    params["aux.weight"]=w[:,384:].astype("f")
    params["aux.bias"]=bias[384:].astype("f")
    return params


def components(x,side,params):
    z=x@params["aux.weight"]+params["aux.bias"]
    return np.column_stack((readout(x,params),z[:,0],4*(z[:,1]-.5),logit(side[:,0]),logit(side[:,2])))


def quality(y,z):
    cut=np.sort(z[~y])[-29]
    return [round(float(roc(y,z)[0]),4),int(sum(z[y]>cut)),int(sum(z[y]>=0)),int(sum(z[~y]>=0))]


def explore():
    data=load()
    keep=data.valid
    original=donor()
    y=data.labels[keep]
    side=data.original[keep]
    teacher=readout(data.pool[keep],original)
    np.testing.assert_allclose(1/(1+np.exp(-teacher)),data.target[keep],atol=1e-5)
    print("rows",sum(~keep),sum(keep),"positive",sum(y),"voices",len(set(data.voice[keep])))
    for name,p in (("parent",side[:,0]),("smart",data.reference),("donor",data.target[keep])):
        print(name,quality(y,logit(p)))
    print("unaligned",quality(y,readout(data.values[1][keep],original)))
    for features in PRESET:
        stats=moments(data,features)
        for reg in (.003,.03,.3,3.,15.):
            p=fold(stats,reg,original)
            z=components(stats[-1],side,p)
            print(features,reg,*[quality(y,t) for t in
                                  (z[:,0],z[:,1],z[:,2],z@[.5,.5,.5,.1,.0],z@[1.,.5,0.,.2,.1])],flush=True)


if __name__=="__main__":
    explore()
