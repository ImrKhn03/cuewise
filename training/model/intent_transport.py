"""Direct, time-specific readouts on the frozen intent GRUs and caller activity.

Calibration uses conversational roles from training calls. No gradients, network
retraining, speaker lookup or transcript input are involved.
"""
from dataclasses import dataclass
import json
import numpy as np
from . import live_program as live
from .live_program import WORK, FOLDER, COLUMNS, ANCHORS, VALID, logodds, sha
from .room_echo import additional

DEST=WORK/"intent"
WIDTH=192
BLOCKS=(("last",1),("last",6),("last",15),("last",25),("first",6),("first",20))
LENGTH=len(COLUMNS)+len(BLOCKS)*WIDTH
AUX=np.arange(7,17)


def hidden(name):
    path=DEST/(name+".npz")
    meta=json.loads(path.with_suffix(".json").read_text())
    if sha(path)!=meta["features"] or any(sha(p)!=v for p,v in meta["code"].items()):
        raise ValueError("stale GRU state")
    with np.load(path) as f:
        return f["h"].astype("f").reshape(-1,WIDTH*len(BLOCKS))


@dataclass
class Frame:
    name: str
    x: np.ndarray
    y: np.ndarray
    group: np.ndarray
    size: int
    ms: np.ndarray
    aligned: np.ndarray
    early_wrong: np.ndarray
    holdout: np.ndarray
    prior: np.ndarray
    active: np.ndarray
    veto: np.ndarray
    route: np.ndarray

    def at(self,ms):
        return self.ms==ms


def activation(name):
    h=hidden(name)
    if name.startswith("timed-"):
        g,d=additional(name)
        n=len(g.original)
        mock=dict(base=np.zeros((n,7)),intent=d["curves"],mic=np.zeros((n,32)),near=np.zeros((n,32)))
        mock["base"][:,0]=g.barge
        mock["base"][:,1]=g.original
        x=live.columns(mock)
        return Frame(name,np.column_stack((x.astype("f"),h)),g.y,np.arange(n)//2,n//2,d["delay"],
                     np.ones(n,bool),np.zeros(n,bool),np.ones(n,bool),g.barge>=.5,g.active,
                     g.active&(g.original>=.5),np.full(n,name))
    v=live.load(name)
    with np.load(FOLDER/(name+".npz")) as f:
        active=f["base"][:,8]>0
    return Frame(name,np.column_stack((v.x.astype("f"),h)),v.outcome,v.group,len(v.positive),v.ms,v.ok,
                 v.at<0,v.test,v.legacy>=0,active,active&(v.echo>=.5),v.source)


def inputs(style,indices):
    base={"live":live.subsets()["intent"],"complete":np.arange(len(COLUMNS)),
          "acoustic":np.r_[AUX,17:27],"intent":AUX,"raw":np.r_[0,AUX],"states":np.array([],int),
          "sparse":np.array([0,7,15,20,21,22,23]),"early":np.array([0,7,15])}
    use=list(base[style])
    for block in indices:
        idx=len(COLUMNS)+WIDTH*block
        use.extend(range(idx,idx+WIDTH))
    result=np.asarray(use,int)
    if not len(result) or len(set(use))!=len(result) or not np.all((result>=0)&(result<LENGTH)):
        raise ValueError("invalid sample columns")
    return result


def moments(training,ms,cols,*,balance=True,sources=None):
    xs=[];ys=[];ws=[]
    for k,a in training.items():
        if k not in ANCHORS or a.name!=k:
            raise ValueError("only training recordings may set the readout")
        mask=a.at(ms)&a.aligned&~a.holdout&a.active
        y=a.y[mask].astype("d")
        if balance:
            w=np.where(y>0,1./sum(y),1./sum(1-y))
        else:
            w=np.full(len(y),1./len(y))
        xs.append(a.x[mask][:,cols])
        ys.append(y)
        ws.append(w*(sources or {}).get(k,1.))
    x,y,w=np.vstack(xs).astype("d"),np.concatenate(ys),np.concatenate(ws)
    w/=w.sum()
    center=w@x
    inverse=1./np.maximum(np.sqrt(w@np.square(x-center)),.025)
    z=(x-center)*inverse
    cov=(z.T*w)@z
    return cols,center,inverse,cov,z.T@(w*y),float(w@y)


def solve(stats,shrink,hidden_shrink=1.):
    cols,center,inverse,cov,rhs,base=stats
    v=np.zeros(LENGTH)
    penalty=np.where(cols>=len(COLUMNS),hidden_shrink,1.)
    beta=np.linalg.solve(cov+np.diag(shrink*penalty),rhs)*inverse
    v[cols]=beta
    return np.r_[v,base-center@beta]


def projection(g,weights):
    x=g.x@weights[:-1]+weights[-1]
    return np.where(g.ms==500,x[:,0],x[:,1])


def selected(g,z,cuts):
    fired=(np.where(g.active,z>=np.where(g.ms==500,*cuts),g.prior))&~g.veto
    return counts(g,fired)


def counts(g,fire):
    ix=np.flatnonzero(fire)
    take=ix[np.unique(g.group[ix],return_index=True)[1]]
    y=g.y[take]
    valid=y&g.aligned[take]
    return np.array([sum(valid),sum(~y),sum(~valid&y),sum(g.early_wrong[take]),
                     sum(valid&(g.ms[take]==500))],int)


def first_grid(g,z,ms,cuts):
    n=len(z)
    matrix=np.full((g.size,len(cuts)),n,np.int32)
    for i,v in enumerate(cuts):
        fire=g.at(ms)&~g.veto&np.where(g.active,z>=v,g.prior)
        idx=np.flatnonzero(fire)
        np.minimum.at(matrix[:,i],g.group[idx],idx)
    return matrix


def grid(g,z,cuts):
    # Stop at the first scheduled read that would stop playback. Ordered
    # chronological indices include accidental starts in the preceding audio.
    x=first_grid(g,z,500,cuts[0])
    y=first_grid(g,z,800,cuts[1])
    idx=np.minimum(x[:,:,None],y[:,None,:])
    valid=g.y&g.aligned
    return np.stack([np.r_[a,False][idx].sum(0) for a in
                    [valid,~g.y,g.y&~g.aligned,g.early_wrong,valid&g.at(500),~g.y&g.at(500)]])


def roc(y,z):
    """Tie-aware AUROC and mean recall from zero through ten percent false alarms."""
    pos=np.sort(z[y])
    neg=np.sort(z[~y])
    if not len(neg) or not len(pos):
        return np.full(2,np.nan)
    a=np.searchsorted(neg,pos,side="right")
    b=np.searchsorted(neg,pos,side="left")
    return np.array([(a+b).mean()/(2*len(neg)),np.clip((b/len(neg)-.9)*10,0,1).mean()])


def ranks(g,z,ms):
    ix=g.at(ms)&g.holdout&g.aligned&g.active
    return roc(g.y[ix],z[ix])
