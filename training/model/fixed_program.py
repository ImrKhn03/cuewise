"""Direct overlap readouts for hosts with timestamped caller onsets."""
from dataclasses import replace
import json
import numpy as np
from . import intent_transport as T, live_program as L, context_fit as E
from .integrity import sha
from .intent_select import logit


WORK=T.WORK
FOLDER=WORK/"fixed"
MODES=("partner","synthetic")
DEV=("floor_dense","open_yap_floor","extra","hive")
TRAIN=T.ANCHORS
CONTROLS=("play-room",)


def check(path):
    rec=json.loads(path.with_suffix(".json").read_text())
    if rec["features"]!=sha(path) or any(sha(k)!=v for k,v in rec["code"].items()):
        raise ValueError("changed fixed onset inputs")
    return rec


def load(partition,key):
    path=FOLDER/(partition+"-"+key+".npz")
    rec=check(path)
    if rec["partition"]!=partition or key!=rec["name"]+"-"+rec["mode"]:
        raise ValueError("wrong overlap source")
    with np.load(path,allow_pickle=False) as f:
        samples=dict(f)
    ids=samples["id"]
    if len(ids)!=rec["events"]*2 or len(set(ids))!=len(ids)//2 or not np.array_equal(ids[::2],ids[1::2]):
        raise ValueError("changed trial order")
    active=samples["active"]
    n=len(ids)
    base=samples["base"]
    ms=samples["ms"]
    target=samples["y"]
    z=samples["intent"]
    valid=samples["valid"]
    holdout=np.array([int(v,16)%5==0 for v in samples["call"]]) if partition=="fit" else np.ones(n,bool)
    if np.any(ms[::2]!=500) or np.any(ms[1::2]!=800):
        raise ValueError("changed read times")
    original=logit(base[:,0])
    correction=2*logit(z[:,0,-20:].max(1))+.4*logit(z[:,5,-8:].mean(1))-4.55
    raw=original+np.where(samples["correction"]&(ms==800),correction,0.)
    zeros=np.zeros((n,32),"f")
    columns=L.columns(dict(intent=z,base=base,mic=zeros,near=zeros))
    h=samples["h"].reshape(n,-1)
    data=T.Frame(key,np.column_stack((columns,h)).astype("f"),target,np.arange(n)//2,n//2,ms,np.ones(n,bool),
                 np.zeros(n,bool),holdout,raw>=0,valid,active&(base[:,1]>=.5),np.full(n,rec["mode"]))
    echo=E.Capture(samples["evidence"],target,active,base[:,1],~target,samples["call"],base[:,0])
    return data,echo,ids


def groups(partition="dev"):
    if partition not in ("dev","fit"):
        raise ValueError("training or development only")
    names=TRAIN if partition=="fit" else DEV
    keys=[n+"-"+m for n in names for m in MODES]
    if partition=="dev":
        keys.extend(CONTROLS)
    result={}
    for key in keys:
        result[key]=load(partition,key)
    for n in names:
        x,y=(result[n+"-"+m] for m in MODES)
        if not np.array_equal(x[2],y[2]) or not np.array_equal(x[0].y,y[0].y):
            raise ValueError("pairing mismatch")
    return result


def summary(d,fire):
    paired=fire.reshape(-1,2)
    y=d.y[::2]
    return [[int(f[y].sum()),int(f[~y].sum())] for f in (paired[:,0],paired[:,1],paired.any(1))]


def projection(training,ms,cols,reg,mult,balanced=True):
    x=[];y=[];w=[]
    for name,(d,g,_) in training.items():
        if name not in {n+"-"+m for n in TRAIN for m in MODES}:
            raise ValueError("unrecognized anchor source")
        keep=d.active&~d.holdout&d.at(ms)
        label=d.y[keep].astype("d")
        w.append(np.where(label>0,1./label.sum(),1./(1.-label).sum()) if balanced else np.full(len(label),1./len(label)))
        x.append(d.x[keep][:,cols])
        y.append(label)
    x,y,w=np.vstack(x).astype("d"),np.concatenate(y),np.concatenate(w)
    w/=w.sum()
    mean=w@x
    scale=1./np.maximum(.025,np.sqrt(w@(x-mean)**2))
    a=(x-mean)*scale
    return T.solve((cols,mean,scale,(a.T*w)@a,a.T@(w*y),w@y),reg/mult,mult)
