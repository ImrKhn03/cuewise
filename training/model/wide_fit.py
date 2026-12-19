"""Closed-form language readouts for the shared encoder. Development partitions only.

One column per (language, recording style). Neither the caller nor runtime has
to supply a domain. Available projections are grouped by language and pooled.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import regional as R, regional_fit as F, domain_fit
from .integrity import sha
from regional_sources import CODES, PHONE
from wide_cache import DEST
from wide_sources import PLAN, DATA, LOCATIONS, WORK

WIDTH=sum(F.WIDTH.get(i,384) for i in F.FEATURES)
PROVENANCE=(*F.PINNED,"eval/wide_sources.py","eval/wide_cache.py","eval/wide_fleurs.py",
            "eval/wide_fleurs_cache.py","training/model/wide_fit.py","training/model/wide_teacher.py")
STYLES=("read","phone","domain","common")
FLEURS=("natural","short","varied")
TELEPHONE=np.asarray([list(CODES).index(code) for code in PHONE])


@dataclass
class Batch:
    data:R.Examples
    styles:np.ndarray
    inputs:dict

    def validate(self):
        d=self.data
        n=len(d.y)
        if (d.x.shape!=(n,WIDTH) or d.logits.shape!=(n,R.ORIGINAL)
                or any(v.shape!=(n,) for v in (d.kind,d.origin,d.valid,self.styles))
                or d.valid.dtype!=bool or set(d.y)!=set(range(R.C))
                or not np.isfinite(d.x).all() or not np.isfinite(d.logits).all()):
            raise ValueError("inconsistent feature batch")
        if (np.any((d.origin=="protect")&~d.valid)
                or np.any(~np.isin(self.styles,np.arange(len(STYLES))))):
            raise ValueError("invalid partition")
        return self


def supplemental(kind,seen,inputs):
    common=kind in ("common","augmented")
    names=list(LOCATIONS.values()) if common else list(CODES)
    code=sha("eval/wide_cache.py" if common else "eval/wide_fleurs_cache.py")
    description={"common":"common","augmented":"aug","fleurs-natural":"more-long",
                 "fleurs-short":"more-short","fleurs-varied":"more-varied"}[kind]
    host=sha(R.BASE)
    plan=sha(PLAN)
    digest=sha(DATA/"common-train.json") if common else None
    for name in names:
        path=DEST/kind/(name+".npz")
        source=path.with_suffix(".json")
        meta=json.loads(source.read_text())
        manifest=digest or sha(DATA/"fleurs-train"/(name+".json"))
        if (meta["code"]!=code or meta["group"]!=name or meta["host"]!=host
                or meta["features"]!=sha(path) or meta["plan"]!=plan or meta["manifest"]!=manifest
                or (common and meta["short"]!=(kind=="augmented"))
                or (not common and "fleurs-"+meta["mode"]!=kind)):
            raise ValueError("unrecognized activation "+str(path))
        inputs[str(path)]=meta["features"]
        inputs[str(source)]=sha(source)
        with np.load(path,allow_pickle=False) as z:
            y=z["y"]
            pcm=z["pcm"]
            valid=z["group"]=="dev"
            if (not len(y) or len(y)!=meta["n"] or set(y)!={list(CODES).index(name)}
                    or set(z["group"])-{"dev","calibrate"} or len(set(pcm))!=len(y)):
                raise ValueError("unexpected supplemental rows")
            # Keep every transformation of a recording and every CommonLanguage speaker folder together.
            fields=[("pcm",pcm)]+([("voice",z["voice"])] if common else [])
            for prefix,field in fields:
                for k,part in zip(field,valid,strict=True):
                    if seen.setdefault((prefix,k),part)!=part:
                        raise ValueError("cross-split "+prefix)
            x=np.concatenate([z[f"x{i}"] for i in F.FEATURES],axis=1)
            yield R.Examples(x,z["x0"],y,np.full(len(y),description),valid,np.full(len(y),kind))


def assemble(common=True,augmented=False,fleurs=()):
    if set(fleurs)-set(FLEURS) or len(set(fleurs))!=len(fleurs) or (augmented and not common):
        raise ValueError("unknown sources")
    inputs={p:sha(p) for p in PROVENANCE}
    for path in (PLAN,R.BASE,*[R.FOLDER/(k+".npz") for k in ("anchors","protect","dev","calibrate","regional","indic")],
                 *[domain_fit.FOLDER/(str(k)+".npz") for k in domain_fit.NAMES]):
        inputs[str(path)]=sha(path)
    d=domain_fit.combined(R.data(F.FEATURES),F.FEATURES)
    ex,ey,used=F.expanded()
    inputs.update({str(R.WORK/"indic"/(k+".npz")):v for k,v in used.items()})
    extra=R.Examples(ex,np.zeros((len(ey),R.ORIGINAL),"f"),ey,np.full(len(ey),"phone"),np.zeros(len(ey),bool),
                     np.full(len(ey),"expanded"))
    chunks=[d,extra]
    seen={}
    for kind in (["common"] if common else [])+(["augmented"] if augmented else [])+["fleurs-"+k for k in fleurs]:
        chunks.extend(supplemental(kind,seen,inputs))
    data=R.Examples(*(np.concatenate([getattr(chunk,k) for chunk in chunks]) for k in R.Examples.__annotations__))
    mode=np.zeros(len(data.y),int)
    mode[data.kind=="phone"]=1
    mode[np.isin(data.kind,["smart","script","domain","anchor"])]=2
    mode[np.isin(data.kind,["common","aug"])]=3
    return Batch(data,mode,inputs).validate()


def partition(batch,combine=()):
    d=batch.data
    style=batch.styles.copy()
    for name in combine:
        style[style==STYLES.index(name)]=0
    codes,target=np.unique(d.y+R.C*style,return_inverse=True)
    if not np.array_equal(codes[:R.C],np.arange(R.C)):
        raise ValueError("missing primary style")
    order=np.tile(np.arange(R.C)[:,None],(1,int(style.max())+1))
    order[codes%R.C,codes//R.C]=np.arange(len(codes))
    return codes,target,order


def mass(batch,weights=(.36,.25,.16,.23),balance=.5,refit=False):
    """Mix input styles at known proportions. Protected examples are never part of a fit."""
    d=batch.data
    if (len(weights)!=len(STYLES) or min(weights)<0 or not np.isfinite(weights).all()
            or not 0<=balance<=1 or sum(weights)<=0):
        raise ValueError("invalid style weights")
    active=(d.origin!="protect") & (refit|~d.valid)
    w=np.zeros(len(d.y))
    raw=np.ones(len(w))
    raw[d.kind=="anchor"]=1.25
    raw[np.isin(d.kind,("short","more-short","aug"))]=.85
    raw[d.kind=="more-varied"]=.75
    for i,value in enumerate(weights):
        ix=active&(batch.styles==i)
        if not ix.any() or not value:
            continue
        total=np.bincount(d.y[ix],weights=raw[ix],minlength=R.C)
        w[ix]=raw[ix]/total[d.y[ix]]**(1. if i==1 else balance)
        w[ix]*=value/w[ix].sum()
    if not np.isfinite(w).all() or w.sum()<=0 or np.any(w[~active]):
        raise ValueError("invalid fit mass")
    return w/w.sum()


def projections(stats,reg,method):
    """Solve the shared covariance system once. The discriminant is a low-rank correction."""
    m,cov,cross,s,base=stats
    if not (np.isfinite(reg) and reg>0) or not np.all(base>0):
        raise ValueError("a style is absent or regularization is invalid")
    regular=cov.copy()
    regular.flat[::len(regular)+1]+=reg
    sol=np.linalg.solve(regular,cross)
    out={}
    if "ridge" in method:
        a=sol/s[:,None]
        out["ridge"]=(a.astype("f"),(base-m@a).astype("f"))
    if "lda" in method:
        # (cov - cross * diag(1/pi) * cross.T + reg I)^-1 * cross * diag(1/pi)
        discriminant=sol@np.linalg.solve(np.diag(base)-cross.T@sol,np.eye(len(base)))
        intercept=-.5*(discriminant*cross).sum(0)/base
        a=discriminant/s[:,None]
        out["lda"]=(a.astype("f"),(intercept-m@a).astype("f"))
    if "centroid" in method:
        # Normalize in Mahalanobis geometry to avoid high-norm classes winning by scale.
        length=np.maximum((sol*cross).sum(0),1e-12)**.5
        a=sol/length/s[:,None]
        out["centroid"]=(a.astype("f"),(-m@a).astype("f"))
    if set(out)!=set(method):
        raise ValueError("unknown projection")
    return out


def reduce(z,order):
    out=z[:,order[:,0]].copy()
    for j in range(1,order.shape[1]):
        np.maximum(out,z[:,order[:,j]],out=out)
    return out


def shared(codes,amount,scale,normalize=False):
    if not 0<=amount<=1 or len(scale)!=len(STYLES):
        raise ValueError("invalid shared weight")
    same=(codes%R.C)[:,None]==(codes%R.C)[None,:]
    mix=same/same.sum(0) if normalize else same
    return ((np.eye(len(codes))*(1.-amount)+amount*mix)*np.array(scale)[:,None][codes//R.C]).astype("f")


def mix_teacher(codes,a,b,teacher,weight):
    """A positive weight can affect only the 11 distinct phone-domain columns."""
    if weight==0:
        return a,b
    columns=[np.flatnonzero(codes==c+R.C) for c in TELEPHONE]
    if not all(len(ix)==1 for ix in columns):
        raise ValueError("distinct phone projections required")
    col=np.concatenate(columns)
    a=a.copy()
    b=b.copy()
    a[:,col]+=teacher[0]*weight
    b[col]+=teacher[1]*weight
    return a,b


def masks(d):
    out={k:d.kind==k for k in np.unique(d.kind)}
    out["eng"]=(d.kind=="smart")&(d.y==R.ENG)
    out["hin"]=(d.kind=="smart")&(d.y==R.HIN)
    for kind in ("long","medium","more-long","more-short","common","aug","phone"):
        selected=d.kind==kind
        out[kind+"_new"]=selected&(d.y>=R.ORIGINAL)
        for region,ids in R.REGIONS.items():
            out[kind+"_"+region]=selected&np.isin(d.y,ids)
    return {str(k):v for k,v in out.items() if v.any()}


def evaluate(d,z):
    hit=z.argmax(axis=1)==d.y
    return {name:[int(hit[ix].sum()),int(ix.sum())] for name,ix in masks(d).items()}


def stats(batch,target,codes,weights,balance,refit=False):
    w=mass(batch,weights,balance,refit)
    return F.moments(batch.data.x,target,w,len(codes))
