"""Development comparisons only. No graph export or confirmation access."""
import argparse
import json
import time

import numpy as np

from . import wide_fit as W, wide_teacher as teacher
from .regional_fit import moments,loss
from .integrity import sha

KEYS="long medium long_new medium_new more-long more-short phone common aug domain eng hin script long_english medium_english".split()


def report(d,z):
    c=W.evaluate(d,z)
    return [c[k][0] if k in c else 0 for k in KEYS]


def run(args):
    t=time.monotonic()
    batch=W.assemble(args.common,args.augmented,args.fleurs)
    d=batch.data
    val=d.select(d.valid)
    codes,target,order=W.partition(batch,args.merge)
    w=W.mass(batch,args.masses,args.balance)
    total=[int(W.masks(val).get(k,np.empty(0,bool)).sum()) for k in KEYS]
    header=dict(args=vars(args),inputs=batch.inputs,code=sha(__file__),
                keys=KEYS,total=total,rows=int(sum(w>0)),columns=len(codes))
    print(len(d.y),int(sum(w>0)),len(val.y),len(codes),round(time.monotonic()-t,1),flush=True)
    print(KEYS,total,flush=True)
    measured=[]
    if args.teacher:
        td=teacher.transferred(.5)
        donor=val.x@td[0]+td[1]
        ids=[codes.tolist().index(k+W.R.C) for k in W.TELEPHONE]
    else:
        donor=None
    stats=moments(d.x,target,w,len(codes))
    print("sufficient statistics",round(time.monotonic()-t,1),flush=True)
    grad=np.isin(val.kind,("long","medium","phone","common","domain","more-long","more-short","aug"))
    for reg in args.reg:
        for name,(a,b) in W.projections(stats,reg,("ridge","lda","centroid")).items():
            raw=val.x@a+b
            spread=float(np.median(raw[grad].std(1)))
            for blend in ((0.,.3) if name=="ridge" else (0.,)):
                z=raw@W.shared(codes,blend,(1.,.9,1.,1.)) if blend else raw.copy()
                z/=spread
                original=W.reduce(z,order)
                base=report(val,original)
                temp=10**np.linspace(-1,.6,17)
                nll=[loss(original[grad],val.y[grad],v) for v in temp]
                item=dict(name=name,reg=reg,blend=blend,counts=base,spread=spread,
                          temp=float(temp[np.argmin(nll)]),loss=min(nll))
                print(name,reg,blend,*base,round(min(nll),3),round(spread,5),flush=True)
                if donor is not None:
                    candidates={}
                    for scale in (.1,.3,.6):
                        u=z.copy()
                        u[:,ids]+=scale*donor
                        candidates[str(scale)]=report(val,W.reduce(u,order))
                    item["teacher"]=candidates
                measured.append(item)
        print(round(time.monotonic()-t,1),flush=True)
    if args.name:
        with (W.WORK/"explore"/(args.name+".json")).open("x") as f:
            json.dump(dict(**header,measured=measured),f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name")
    p.add_argument("--common",action="store_true")
    p.add_argument("--augmented",action="store_true")
    p.add_argument("--fleurs",nargs="*",default=[],choices=W.FLEURS)
    p.add_argument("--reg",nargs="+",type=float,default=[.001,.01,.1,.5,2.])
    p.add_argument("--balance",type=float,default=.5)
    p.add_argument("--masses",nargs=4,type=float,default=[.36,.25,.16,.23])
    p.add_argument("--merge",nargs="*",default=[],choices=W.STYLES[1:])
    p.add_argument("--teacher",action="store_true")
    run(p.parse_args())
