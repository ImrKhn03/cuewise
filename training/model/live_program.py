"""Transport existing donor scores into two direct overlap projections."""
import json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from .integrity import sha
from .intent_select import logit

WORK=Path("runs/full-v097")
FOLDER=WORK/"live"
ANCHORS=("floor_dense","open_yap_floor","otospeech_280h")
VALID=("synthetic","partner","device","dry","pure","echo")
# Score source, trailing frames, aggregation and transformation. The acoustic
# evidence is observed at 32 ms, transferred intent at 20 ms.
COLUMNS=(
    ("barge",1,"mean","logit"),("echo",1,"mean","logit"),("back",1,"mean","logit"),
    ("end",1,"mean","logit"),("hold",1,"mean","logit"),("complete",1,"mean","logit"),
    ("mic",1,"mean","logit"),
    ("floor",20,"max","logit"),("floor",12,"mean","logit"),("floor",5,"mean","logit"),
    ("take",20,"max","logit"),("negative",20,"max","logit"),("ack",20,"max","logit"),
    ("ack",12,"mean","logit"),("silence",8,"mean","logit"),
    ("speech",8,"mean","logit"),("speech",18,"mean","logit"),
    ("near",5,"mean","raw"),("near",12,"mean","raw"),("near",25,"mean","raw"),
    ("caller",5,"mean","raw"),("caller",10,"mean","raw"),("caller",16,"mean","raw"),
    ("caller",25,"mean","raw"),("caller",12,"max","raw"),
    ("voice",5,"mean","raw"),("voice",16,"mean","raw"),
)
CURVES=("floor","take","negative","ack","silence","speech")
SIMPLE=("barge","echo","back","end","hold","complete","mic")


def logodds(p):
    return np.clip(logit(p),-6.,6.)


def columns(a):
    values={key:a["base"][:,i:i+1] for i,key in enumerate(SIMPLE)}
    values.update({key:a["intent"][:,i] for i,key in enumerate(CURVES)})
    values.update(voice=a["mic"],near=a["near"],caller=a["mic"]*a["near"])
    result=[]
    for key,n,op,kind in COLUMNS:
        z=values[key][:,-n:]
        p=z.max(1) if op=="max" else z.mean(1)
        result.append(logodds(p) if kind=="logit" else p)
    return np.column_stack(result)


@dataclass
class Data:
    name: str
    group: np.ndarray
    x: np.ndarray
    outcome: np.ndarray
    source: np.ndarray
    ms: np.ndarray
    at: np.ndarray
    aligned: np.ndarray
    test: np.ndarray
    legacy: np.ndarray
    echo: np.ndarray
    positive: np.ndarray

    @property
    def ok(self):
        return self.aligned&(self.at>=0)&(self.at<=1000)


def load(name):
    f=FOLDER/(name+".npz")
    training=name in ANCHORS
    meta=json.loads((f.with_suffix(".json") if training else FOLDER/"data.json").read_text())
    correct=meta["features"] if training else meta["groups"][name]["sha"]
    if sha(f)!=correct or any(sha(p)!=v for p,v in meta["code"].items()):
        raise ValueError("changed live activation "+name)
    with np.load(f,allow_pickle=False) as data:
        i,t,start,ms,held,y=data["index"].T
        if training:
            which=data["cases"][:,2]
            pos=data["cases"][:,3]=="take"
        else:
            with np.load(WORK/"room"/(name+".npz")) as src:
                pos=src["index"][:,2]=="take"
                which=np.full(len(pos),name)
        x=columns(data)
        p,e=data["base"][:,:2].T
        intent=logit(data["intent"][:,0,-20:].max(1))
        voice=logit(data["intent"][:,5,-8:].mean(1))
        present=data["base"][:,7]>0
        legacy=np.where((ms==800)&present,logit(p)+2*intent+.4*voice-4.55,logit(p))
        onset=(start>=-150*16)&(start<=350*16)
        if name in ("pure","echo"):
            onset[:]=False
        return Data(name,i,x,y>0,which[i],ms,t/16.,onset,held>0,legacy,e,pos)


def count(g,fire,detail=False):
    idx=np.flatnonzero(fire)
    sel=idx[np.unique(g.group[idx],return_index=True)[1]]
    take=g.outcome[sel]
    good=g.ok[sel]&take
    early=g.ms[sel]==500
    result=[sum(good),sum(~take),sum(~good&take),sum(g.at[sel]<0),sum(good&early)]
    if detail:
        return dict(zip(("caught","false_stops","wrong_time","before","early"),map(int,result)))
    return np.array(result,int)


def solve(anchors,ms,shrink,subset,holdout=True):
    inputs=[]; labels=[]; weights=[]
    for name,d in anchors.items():
        mask=(d.ms==ms)&d.ok
        if holdout:
            mask&=~d.test
        y=d.outcome[mask].astype("d")
        w=np.where(y>0,1./sum(y),1./sum(1-y))
        inputs.append(d.x[mask])
        labels.append(y)
        weights.append(w)
    x,y,w=np.vstack(inputs),np.concatenate(labels),np.concatenate(weights)
    w/=w.sum()
    avg=w@x
    sd=np.maximum(.08,np.sqrt(w@((x-avg)**2)))
    z=((x-avg)/sd)[:,subset]
    lhs=z.T@(w[:,None]*z)
    rhs=z.T@(w*y)
    beta=np.linalg.solve(lhs+shrink*np.eye(len(rhs)),rhs)
    v=np.zeros(x.shape[1])
    v[subset]=beta/sd[subset]
    return np.r_[v,.5-avg@v]


def score(g,weights):
    z=g.x@weights[:-1]+weights[-1]
    return np.where(g.ms==500,z[:,0],z[:,1])


def evaluate(groups,weights,thresholds):
    return {k:count(g,(score(g,weights)>=np.where(g.ms==500,*thresholds)) & (g.echo<.5))
            for k,g in groups.items()}


def subsets():
    return {"all":np.arange(len(COLUMNS)),
            "intent":np.array([0,1,2,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24]),
            "compact":np.array([0,2,7,8,10,11,12,15,16,20,21,22,23]),
            "tiny":np.array([0,7,8,15,20,22]),
            "simple":np.array([0,7,8,10,15,20,22,23]),
            "prior":np.array([0,7,15,20,22])}


def screen():
    # Candidate thresholds are chosen on training conversations only.
    anchors={n:load(n) for n in ANCHORS if (FOLDER/(n+".npz")).exists()}
    groups={n:load(n) for n in VALID}
    print("anchor sources",list(anchors))
    print("legacy",{k:count(g,(g.legacy>=0)&(g.echo<.5)).tolist() for k,g in groups.items()})
    for name,subset in subsets().items():
        for shrink in (.01,.1,.4,1.5):
            w=np.stack([solve(anchors,d,shrink,subset) for d in (500,800)],axis=1)
            scores={k:score(g,w) for k,g in anchors.items()}
            neg=[np.concatenate([scores[k][g.ok&g.test&~g.outcome&(g.ms==d)] for k,g in anchors.items()]) for d in (500,800)]
            for a,b in [(99.,95.),(98.,94.),(98.,92.),(97.,92.)]:
                cuts=[float(np.percentile(v,q)) for v,q in zip(neg,(a,b))]
                result=evaluate(groups,w,cuts)
                print(name,shrink,int(a),int(b),np.round(cuts,3),*[",".join(map(str,r.tolist())) for r in result.values()],flush=True)


if __name__=="__main__":
    screen()
