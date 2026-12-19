"""Select a playback-aware residual on earlier development overlaps, with a fixed stopping cost."""
import json
import numpy as np
import torch

from .activity import WORK, PLAN, FINAL
from .overlap_cache import read, groups, FLOOR
from .activity_build import load_activity
from .integrity import sha
from .duplex_fit import floor_report, stack


def prepare(d,net):
    with torch.no_grad():
        curve = np.concatenate([net(torch.tensor(m))[:,0].sigmoid().numpy() for m in np.array_split(d["mel"], 8)])
    summary = curve.reshape(-1,7,10).mean(-1)
    z=d["z"].astype(float)
    offset=z[:,1]-np.logaddexp(z[:,0],z[:,2])
    if not np.allclose(d["barge"],1/(1+np.exp(-offset)),atol=2e-6):
        raise ValueError("inconsistent baseline logits")
    return dict(x=np.column_stack((d["features"],summary)).astype(float), y=d["y"], skip=d["skip"],
                ok=d["echo"]<.5, offset=offset)


def fit(d,ridge,voice):
    # The log-odds update changes just the barge-in coordinate of the 3-way softmax.
    x,y,z=[torch.as_tensor(d[k],dtype=torch.float64) for k in ("x","y","offset")]
    mean,scale=x.mean(0),x.std(0).clamp_min(.03)
    x=(x-mean)/scale
    if not voice:
        x[:,166:]=0
    w=torch.zeros(x.shape[1],dtype=x.dtype,requires_grad=True)
    b=torch.zeros((),dtype=x.dtype,requires_grad=True)
    opt=torch.optim.LBFGS((w,b),max_iter=90,line_search_fn="strong_wolfe")
    def step():
        opt.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(z+x@w+b,y)+ridge*w.square().sum()
        loss.backward()
        return loss
    opt.step(step)
    w=w.detach()/scale
    return w.numpy(),float(b.detach()-mean@w)


def evaluate(d,delta):
    action=d["ok"] & (d["offset"]+np.where(d["skip"],0,delta)>=0)
    return floor_report(d["y"],action)


def main():
    torch.set_num_threads(1)
    net=load_activity()
    g=groups()
    data={n:prepare(read(n,r),net) for n,r in g.items()}
    names=[*FLOOR,"extra","play_val"]
    before={n:evaluate(data[n],0) for n in names}
    if (before["extra"]["caught"],before["extra"]["stops"])!=(9,16):
        raise ValueError("previous replay changed")
    print(before,flush=True)
    best=None
    choices=[]
    for voice in (True,False):
        train=stack(data["train"],data["play_train"])
        for ridge in (.001,.01,.05):
            w,b=fit(train,ridge,voice)
            raw={n:data[n]["x"]@w+b for n in names}
            for mix in (.25,.5,.75,1.):
                for shift in np.arange(-.5,1.01,.05).round(2):
                    trial={n:evaluate(data[n],mix*raw[n]+shift) for n in names}
                    gain={n:trial[n]["caught"]-before[n]["caught"] for n in names}
                    cost={n:trial[n]["stops"]-before[n]["stops"] for n in names}
                    if cost["play_val"]>0 or max(cost.values())>2 or sum(cost.values())>0:
                        continue
                    if min(gain.values()) < -2 or gain["extra"]<0 or sum(gain.values())<=0:
                        continue
                    utility=sum(gain.values())-2*sum(cost.values())+min(4,gain["extra"])
                    row=dict(voice=voice,ridge=ridge,mix=mix,shift=float(shift),metrics=trial,utility=utility)
                    choices.append(row)
                    if best is None or utility>best[0]:
                        best=utility,mix*w,mix*b+shift,row
    if best is None:
        best=0,np.zeros(173),0,dict(metrics=before,utility=0)
    out=WORK/"overlap.npz"
    with out.open("xb") as f:
        np.savez(f,weight=best[1].astype("f"),bias=np.float32(best[2]))
    info=dict(code=sha(__file__),parent=sha(FINAL),plan=sha(PLAN),weights=sha(out),
              activity=sha(WORK/"activity.npz"),counts={k:len(v) for k,v in g.items()},
              cache={k:sha(WORK/(k+".npz")) for k in g},before=before,selected=best[3],
              qualified=len(choices),alternatives=[max((r["utility"] for r in choices if r["voice"]==v),default=None)
                                                    for v in (True,False)])
    print(info["selected"],info["alternatives"])
    with (WORK/"overlap.json").open("x") as f:
        json.dump(info,f,indent=2)


if __name__=="__main__":
    main()
