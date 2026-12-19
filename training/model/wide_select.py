"""Select a single multilingual readout using unsealed development folds.

The covariance and language centroids are solved once per set of weights.
Different recording conditions share language evidence. No call-time domain
label, second network or transcript is needed.
"""
import argparse
import json
from itertools import product
import time

import numpy as np

from . import wide_fit as W
from .integrity import sha

F,R=W.F,W.R
OUT=W.WORK/"language"
CODES=tuple(W.CODES)
KEYS=("long","medium","long_new","medium_new","more-long","more-short","common","aug",
      "phone","domain","eng","hin","script","long_english","medium_english",
      "common_new","aug_new","long_indic","medium_indic","long_europe","medium_europe")
# Measure original development cohorts and new speaker folders separately.
PROFILE=(.35,.55,.30,.50,.20,.35,.80,.85,3.,5.,2.,2.,4.,3.,3.,.3,.35,.25,.35,.15,.25)
GOALS=dict(eng=223,hin=222,script=15,long_english=23,medium_english=22,domain=208,
           long=1086,medium=930,phone=339)
PENALTY=dict(eng=110,hin=95,script=50,long_english=45,medium_english=38,domain=28,
             long=4,medium=2,phone=6)
PROFILES={
    "balanced":((.36,.25,.16,.23),.5),
    "calls":((.27,.32,.17,.24),.8),
    "clear":((.48,.24,.13,.15),.7),
    "spoken":((.30,.30,.10,.30),.15),
}
GRID=dict(reg=(.0005,.006,.04),fraction=(0.,.45,.85,1.),shared=(0.,.2,.4),
          phone=(.8,1.,1.2),domain=(.85,1.,1.2),common=(.8,1.,1.15),
          english=(0.,.45,.9,1.35,1.8,2.25,2.7),hindi=(0.,.3,.6,.9,1.2,1.5,1.8))


def evaluate(d,z):
    measures=W.evaluate(d,z)
    return {k:measures.get(k,[0,0]) for k in KEYS}


def prior(batch):
    # The old readout was refitted on older development rows. Only compare
    # on new, previously unobserved rows and protected examples.
    with np.load(F.WEIGHTS,allow_pickle=False) as f:
        w=dict(f)
    if sha(F.WEIGHTS)!=json.loads(F.CHOICE.read_text())["weights"] or w["prior"]!=0.:
        raise ValueError("unrecognized parent")
    d=batch.data
    rows=d.valid&np.isin(d.origin,("protect","common","augmented","fleurs-natural","fleurs-short","fleurs-varied"))
    v=d.select(rows)
    return evaluate(v,W.reduce(v.x@w["A"]+w["b"],w["order"]))


def grade(c):
    utility=np.dot(np.asarray(PROFILE),c)
    gaps={k:GOALS[k]-c[KEYS.index(k)] for k in GOALS}
    return utility-sum(np.maximum(0,v)*PENALTY[k] for k,v in gaps.items())


def fair_mask(d):
    masks=W.masks(d)
    return np.stack([masks.get(k,np.zeros(len(d.y),bool)) for k in KEYS]).astype("f")


def best_bias(z,d,masks,grid=GRID):
    """At fixed slopes only the English and Hindi offsets move.

    Compare each against the best other logit and the true target. Prefer
    the smallest offset when accuracy is tied. All predictions are 48-way.
    """
    eng,hin=R.ENG,R.HIN
    loc=np.arange(len(d.y))
    values=z.copy()
    values[:,[eng,hin]]=-np.inf
    competitor=values.argmax(1)
    top=values[loc,competitor]
    left,right=np.array(list(product(grid["english"],grid["hindi"])),dtype="f").T
    a=z[:,eng,None]+left
    b=z[:,hin,None]+right
    eng_wins=((a>top[:,None])|((a==top[:,None])&(eng<competitor[:,None])))&(
        (a>b)|((a==b)&(eng<hin)))
    hin_wins=(~eng_wins)&((b>top[:,None])|((b==top[:,None])&(hin<competitor[:,None])))
    predicted=np.where(eng_wins,eng,np.where(hin_wins,hin,competitor[:,None]))
    count=masks@(predicted==d.y[:,None]).astype("f")
    merits=grade(count)-.8*(left+right)
    i=int(np.argmax(merits))
    return dict(score=float(merits[i]),english=float(left[i]),hindi=float(right[i]),
                counts=dict(zip(KEYS,map(int,count[:,i]),strict=True)))


def component(values,selected):
    ridge,centroid=values["ridge"],values["centroid"]
    a=selected["fraction"]
    wr=(1.-a)/selected["scales"][0]
    wc=a/selected["scales"][1]
    return tuple(np.asarray(wr*u+wc*v,"f") for u,v in zip(ridge,centroid,strict=True))


def parameters(projections,codes,order,selected,temp=1.):
    a,b=component(projections,selected)
    matrix=W.shared(codes,selected["shared"],(1.,selected["phone"],selected["domain"],selected["common"]))
    offset=(codes%R.C==R.ENG)*selected["english"]+(codes%R.C==R.HIN)*selected["hindi"]
    return dict(A=((a@matrix)/temp).astype("f"),b=((b@matrix+offset)/temp).astype("f"),
                order=order.astype(np.int64),prior=np.float32(0.))


def score_grid(val,codes,order,stats,grid=GRID):
    masks=fair_mask(val)
    use=val.origin!="protect"
    rows=[]
    for reg in grid["reg"]:
        views=W.projections(stats,reg,("ridge","centroid"))
        raw=[val.x@a+b for a,b in views.values()]
        scales=[float(np.median(z[use].std(1))) for z in raw]
        if min(scales)<1.e-8:
            raise ValueError("zero activation spread")
        for fraction in grid["fraction"]:
            q=(1.-fraction)*raw[0]/scales[0]+fraction*raw[1]/scales[1]
            for shared,phone,domain,common in product(grid["shared"],grid["phone"],grid["domain"],grid["common"]):
                matrix=W.shared(codes,shared,(1.,phone,domain,common))
                z=W.reduce(q@matrix,order)
                proposal=best_bias(z,val,masks,grid)
                rows.append(dict(**proposal,reg=reg,fraction=fraction,shared=shared,phone=phone,domain=domain,
                                 common=common,scales=scales))
        best=max(rows,key=lambda r:r["score"])
        print(reg,best["score"],list(best["counts"].values()),flush=True)
    return sorted(rows,key=lambda r:-r["score"])


def logits(d,weights):
    return W.reduce(d.x@weights["A"]+weights["b"],weights["order"])


def label_report(val,z):
    return {kind:F.by_language(val,z,kind) for kind in sorted(set(map(str,val.kind)))}


def run(profile,name,fleurs,augmented,refit=False):
    t=time.monotonic()
    batch=W.assemble(True,augmented,fleurs)
    d=batch.data
    val=d.select(d.valid)
    codes,target,order=W.partition(batch)
    weights,balance=PROFILES[profile]
    before=prior(batch)
    print("rows",len(d.y),len(val.y),len(codes),"parent on new data",before,flush=True)
    stats=W.stats(batch,target,codes,weights,balance)
    print("moments",round(time.monotonic()-t,1),flush=True)
    rows=score_grid(val,codes,order,stats)
    chosen=rows[0]
    print("chosen",chosen,round(time.monotonic()-t,1),flush=True)
    methods=("ridge","centroid")
    views=W.projections(stats,chosen["reg"],methods)
    p=parameters(views,codes,order,chosen)
    z=logits(val,p)
    actual=evaluate(val,z)
    differences={k:actual[k][0]-v for k,v in chosen["counts"].items() if actual[k][0]!=v}
    if differences:
        print("float32 projection differences",differences,flush=True)
    keep=val.origin!="protect"
    temperatures=np.geomspace(.2,2.,61)
    loss=[F.loss(z[keep],val.y[keep],v) for v in temperatures]
    temp=float(temperatures[np.argmin(loss)])
    if refit:
        stats=W.stats(batch,target,codes,weights,balance,True)
        views=W.projections(stats,chosen["reg"],methods)
    p=parameters(views,codes,order,chosen,temp)
    protected=val.select(~keep)
    check=evaluate(protected,logits(protected,p))
    thresholds={k:v for k,v in GOALS.items() if k in ("eng","hin","script")}
    ok=all(check[k][0]>=v for k,v in thresholds.items())
    report=dict(name=name,profile=profile,fractions=weights,balance=balance,augmented=augmented,fleurs=fleurs,
        n=len(d.y),validation=len(val.y),targets=len(codes),fitted=int(np.count_nonzero(W.mass(batch,weights,balance,refit))),
        refit=refit,settings=chosen,readout=actual,before=before,by_language=label_report(val,z),
        protected={k:check[k] for k in thresholds},protected_ok=ok,temperature=temp,loss=min(loss),
        drift=differences,top=rows[:10],plan=sha(W.PLAN),code=sha(__file__),inputs=batch.inputs,codes=CODES,
        target_order=list(map(int,codes)),training_rows_only=True)
    print("final protected",report["protected"],ok,"temp",temp,"loss",min(loss),flush=True)
    OUT.mkdir(exist_ok=True)
    path=OUT/(name+".npz")
    with path.open("xb") as f:
        np.savez_compressed(f,**p)
    report["weights"]=sha(path)
    with path.with_suffix(".json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print("elapsed",round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--profile",choices=PROFILES,default="balanced")
    parser.add_argument("--fleurs",nargs="+",default=["natural","short"],choices=W.FLEURS)
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--no-aug",action="store_true")
    args=parser.parse_args()
    run(args.profile,args.name,args.fleurs,not args.no_aug,args.refit)
