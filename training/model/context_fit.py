"""Estimate a single echo gate with both waveform and spectral-envelope evidence."""
from dataclasses import replace
import json
import numpy as np
from .echo_program import Capture, FOLDER, GROUPS, WORK, load, logit, fit, projection, count, sha
from .room_echo import additional, predict

CONTEXT=WORK/"context"
SET=("val","history","room","real")
EXTRA=("timed-synthetic","timed-partner","live-synthetic","live-partner","live-device","live-dry","live-pure","live-echo","live-double")


def read(name):
    path=CONTEXT/(name+".npz")
    meta=json.loads(path.with_suffix(".json").read_text())
    if sha(path)!=meta["features"] or any(sha(p)!=v for p,v in meta["code"].items()):
        raise ValueError("stale echo measurements "+name)
    with np.load(path,allow_pickle=False) as f:
        if name=="field":
            return Capture(np.c_[f["x"],f["extra"]],f["y"]>.5,f["active"],f["echo"],
                           f["kind"]=="double_talk",f["call"],f["barge"])
        g=load(name) if name in GROUPS else additional(name)[0]
        return replace(g,x=np.c_[g.x,f["extra"]])


def all_data(extra=()):
    data={k:read(k) for k in ("train","field",*SET,*extra)}
    if set(data["field"].call)&set(data["real"].call):
        raise ValueError("device overlap")
    if not np.all(data["field"].y[::2]&data["field"].double[1::2]):
        raise ValueError("unmatched echo samples")
    return data


def selected(data,keys):
    return {k:replace(g,x=g.x[:,keys]) for k,g in data.items()}


def parameters(data,*,cross,shrink,mass):
    return fit({"train":data["train"],"real":data["field"]},cross=cross,shrink=shrink,real_mass=mass)


def checks(g,s,ts):
    def hits(ids):
        z=np.sort(s[ids])
        return len(z)-np.searchsorted(z,ts)
    stop=g.y&(g.barge>=.5)
    return hits(g.y),hits(~g.y),hits(g.double),sum(stop)-hits(stop)


def screen(groups,results,lo,hi,scale,*,strict=True):
    ts=np.linspace(.45,1.10,326)
    rows=[]
    valid=np.ones(len(ts),bool)
    for name,lim in zip(SET,((365,5,0,0),(543,23,7,0),(234,0,0,1),(186,3,3,0))):
        g=groups[name]
        s=results[name]+scale*logit(g.original)
        prior=g.original>=.5
        s=np.where(g.active&(g.original>=lo)&(g.original<hi),s,np.where(prior,2.,-2.))
        t,f,q,st=checks(g,s,ts)
        rows.append([t,f,q,st])
        valid&=(t>=lim[0])&(f<=lim[1])&(q<=lim[2])&(st<=lim[3])
        if not valid.any():
            return None
    ix=np.flatnonzero(valid)
    # Seek high recognition at low double-talk cost. Give preference to
    # stable thresholds with room on both sides.
    utility=rows[0][0]*.14+rows[1][0]*.11+rows[2][0]*.3+rows[3][0]-rows[1][2]*1.4-rows[3][2]*2.2
    if strict:
        ix=ix[(ix>ix[0]+2)&(ix<ix[-1]-2)]
    if not len(ix):
        return None
    j=ix[utility[ix].argmax()]
    return dict(value=round(float(utility[j]),4),threshold=round(float(ts[j]),4),
                prior=scale,lo=lo,hi=hi,counts=np.asarray(rows)[:,:,j].tolist())
