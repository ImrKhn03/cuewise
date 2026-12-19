"""Transport paired playback evidence to a quadratic readout on microphone + reference."""
from dataclasses import dataclass
import json
import numpy as np
from .echo_program import Capture, load, projection, signals, sha, FOLDER, GROUPS, logit, fit


def devices():
    source = [load("extra" + str(i)) for i in range(1,4)]
    fitcalls = set()
    for part in source:
        if set(part.call) & fitcalls:
            raise ValueError("a recording crosses calibration shards")
        fitcalls.update(part.call)
        if (not np.all(part.y[::2] & part.double[1::2]) or
                not np.array_equal(part.call[::2], part.call[1::2])):
            raise ValueError("unmatched playback")
    if set(load("real").call) & fitcalls:
        raise ValueError("cross-partition recording")
    return Capture(*(np.concatenate([getattr(p,k) for p in source]) for k in Capture.__annotations__))


def additional(name):
    info=json.loads((FOLDER/"development.json").read_text())
    path=FOLDER/(name+".npz")
    if any(sha(k)!=v for k,v in info["code"].items()) or sha(path)!=info["activations"][path.name]:
        raise ValueError("changed playback capture")
    with np.load(path) as f:
        records=dict(f)
    a=records["active"]
    g=Capture(records["x"],records.get("y",a),a,records["echo"],~a,np.array([""]*len(a)),records.get("barge",a))
    return g,records


def qda(general,room,real_mass,reg,curvature,dc_weight=.5,negative=1.):
    """Regularized Gaussian class separation, scaled to a difference in class means of one."""
    arr=[]; weights=[]; labels=[]
    for g,mass in ((general,1.),(room,real_mass)):
        mask=g.active
        arr.append(signals(g)[mask])
        y=g.y[mask]
        w=np.where(g.double[mask],1.,dc_weight)
        w[y]/=w[y].sum()
        w[~y]/=w[~y].sum()
        weights.append(w*mass)
        labels.append(y)
    raw,w,y=np.vstack(arr),np.concatenate(weights),np.concatenate(labels)
    w/=w.sum()
    center=w@raw
    inverse=1./np.maximum(.001,np.sqrt(w@((raw-center)**2)))
    z=np.clip((raw-center)*inverse,-3.,3.)
    def cov(positive):
        a=z[y==positive]
        u=w[y==positive]
        u/=u.sum()
        m=u@a
        return m,(a.T*u)@a-np.outer(m,m)
    a,A=cov(True)
    b,B=cov(False)
    common=(A+negative*B)/(1.+negative)
    eye=np.eye(len(b))*reg
    pos=np.linalg.inv(common*(1-curvature)+A*curvature+eye)
    neg=np.linalg.inv(common*(1-curvature)+B*curvature+eye)
    matrix=(neg-pos)*.5
    linear=a@pos-b@neg
    f=z@linear+((z@matrix)*z).sum(1)
    m0,m1=[np.average(f[y==v],weights=w[y==v]) for v in (False,True)]
    scale=1./max(1e-6,m1-m0)
    return {k:np.asarray(v,"f") for k,v in dict(center=center,inverse=inverse,linear=linear*scale,
            absolute=np.zeros_like(linear),cross=matrix*scale,bias=-m0*scale).items()}


def predict(g,params,blend,cut,*,low=0.,high=1.,slope=12.):
    """Preserve a confident direct-match result and any silent-reference score."""
    p=g.original
    score=projection(g,params)+blend*logit(p)
    value=1/(1+np.exp(-np.clip((score-cut)*slope,-50.,50.)))
    return np.where(g.active&(p>=low)&(p<high),value,p)
