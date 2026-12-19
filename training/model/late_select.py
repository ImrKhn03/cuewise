"""Select a sparse readout using archived development predictions, before new calls."""
import json
from itertools import product
import numpy as np
from .late_transfer import WORK, verify, sha
from .intent_select import logit


def read_data():
    verify()
    info=json.loads((WORK/"dev.json").read_text())
    if info["freeze"]!=sha(WORK/"freeze.json"):
        raise ValueError("different development plan")
    data={}
    for name,digest in info["files"].items():
        path=WORK/(name+".npz")
        if sha(path)!=digest:
            raise ValueError("changed activations")
        with np.load(path,allow_pickle=False) as f:
            data[name]=f["values"].astype(float)
    return data


def counts(a,late):
    y=a[:,0]>0
    early=a[:,1]>0
    final=early|late
    return dict(positive=int(sum(y)),negative=int(sum(~y)),caught=int(sum(y&final)),stops=int(sum(~y&final)),
                late_caught=int(sum(y&late)),late_stops=int(sum(~y&late)))


def projection(a,frames,mode):
    z=a[:,6:].reshape(-1,2,50)
    floor=z[:,0,-frames:]
    intent=floor.max(1) if mode=="max" else floor.mean(1)
    # Activity over the last 160 ms helps discount short acknowledgments.
    return logit(intent), logit(z[:,1,-8:].mean(1))


def classify(a,frames,mode,weight,activity,bias):
    intent,speech=projection(a,frames,mode)
    score=logit(a[:,3])+intent*weight+speech*activity+bias
    return np.where(a[:,4]>0,(score>=0)&(a[:,5]==0),a[:,2]>0)


def choose(data):
    baseline={k:counts(a,a[:,2]>0) for k,a in data.items()}
    best=None
    valid_count=0
    shifts=np.arange(-6.,3.01,.05).round(2)
    for frames,mode in product((5,10,20,40),("max","mean")):
        x={k:projection(a,frames,mode) for k,a in data.items()}
        for w,v in product((0.,.25,.5,1.,1.5,2.,3.,4.),(0.,.1,.2,.4,.6,1.,1.5)):
            if w+v==0:
                continue
            feasible=np.ones(len(shifts),bool)
            totals=np.zeros((len(shifts),4),int)
            for k,a in data.items():
                score=logit(a[:,3])+w*x[k][0]+v*x[k][1]
                # Only events not already stopped at 500 ms can affect cumulative counts.
                active=(a[:,1]==0)&(a[:,4]>0)&(a[:,5]==0)
                for label in (0,1):
                    mask=active&(a[:,0]==label)
                    cut=np.sort(-score[mask])
                    delta=np.searchsorted(cut,shifts,side="right")-int(a[mask,2].sum())
                    improvement=delta if label else -delta
                    feasible &= improvement>=0
                    if k!="play_room":
                        totals[:,(0 if label else 2)+int(k.endswith("_synthetic"))]+=improvement
            for i in np.flatnonzero(feasible):
                gp,gs,sp,ss=map(int,totals[i])
                if gs<1:
                    continue
                valid_count+=1
                # Prefer balanced gains, then fewer mistakes across the two sources.
                rank=(min(gp,gs),sp+ss,gp+gs,-(w+v),-abs(float(shifts[i])))
                if best is None or rank>best["rank"]:
                    best=dict(rank=rank,choice=dict(frames=frames,mode=mode,weight=w,activity=v,bias=float(shifts[i])))
    if not best:
        raise ValueError("no eligible transfer")
    result={k:counts(a,classify(a,**best["choice"])) for k,a in data.items()}
    if any(result[k]["caught"]<b["caught"] or result[k]["stops"]>b["stops"] for k,b in baseline.items()):
        raise ValueError("selected counts disagree")
    return dict(**best,qualified=valid_count,baseline=baseline,candidate=result)


def main():
    result=choose(read_data())
    result.update(code=sha(__file__),dev=sha(WORK/"dev.json"))
    with (WORK/"choice.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(result["choice"],result["rank"],result["qualified"])


if __name__=="__main__":
    main()
