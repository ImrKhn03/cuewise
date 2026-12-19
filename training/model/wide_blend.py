"""Transfer the stronger recording domains while guarding existing languages.

Use the pre-refit version of the parent for development. The previous final
matrix saw some development rows, so it is used only after the blend is fixed.
"""
import argparse
from itertools import product
import json
import time

import numpy as np

from . import wide_select as L
from .integrity import sha

F,W,R,OUT=L.F,L.W,L.R,L.OUT
GOALS={**L.GOALS,"long_english":24,"medium_english":23,"domain":209}
GRID={"english":[0.,.6,1.2,1.8,2.4,3.,3.6],"hindi":[0.,.4,.8,1.2,1.6]}
BASE="anchor"
ORDER=("read","phone","domain","common")


def anchor(batch):
    source=json.loads(F.CHOICE.read_text())
    if source["weights"]!=sha(F.WEIGHTS) or source["codes"]!=list(W.CODES):
        raise ValueError("unknown original choice")
    # Reconstruct the older development solution. Exclude all additional
    # CommonLanguage and FLEURS captures, and every validation speaker.
    d=batch.data
    mask=~np.isin(d.origin,("common","augmented","expanded","fleurs-natural","fleurs-short","fleurs-varied"))
    host=d.select(mask)
    added=d.origin=="expanded"
    x=np.concatenate([host.x,d.x[added]])
    ey=d.y[added]
    codes,target,order=F.partition(host,ey)
    weights=F.row_weights(host.kind,host.origin,host.valid,host.y,ey,source["fraction"],False)
    a,b=R.project(F.moments(x,target,weights,len(codes)),source["reg"])
    mix,bias=F.transfer(codes,source)
    t=source["temperature"]
    result=dict(A=(a@mix/t).astype("f"),b=((b@mix+bias)/t).astype("f"),
                order=order.astype(np.int64),prior=np.float32(0.))
    val=host.select(host.valid)
    counts=F.counts(val,L.logits(val,result))
    if counts!=source["counts"]:
        raise ValueError(f"unexpected base results {counts} {source['counts']}")
    with np.load(F.WEIGHTS,allow_pickle=False) as old:
        if not np.array_equal(result["order"],old["order"]):
            raise ValueError("language mismatch")
    return result


def routes(codes,mix):
    parts=np.array([mix[k] for k in ORDER],dtype="f")
    if (not np.isfinite(parts).all() or (parts<0).any() or (parts>1.4).any()
            or not np.all(codes//R.C<len(parts))):
        raise ValueError("invalid language mix")
    return parts[codes//R.C]


def merge(base,wide,codes,settings):
    n=base["A"].shape[1]
    order=wide["order"]
    if (not np.array_equal(order[:,:3],base["order"]) or not np.array_equal(codes[:n]//R.C<3,np.ones(n,bool))
            or np.any(codes[n:]//R.C!=3) or len(codes)!=wide["A"].shape[1]
            or base["prior"]!=0. or wide["prior"]!=0.):
        raise ValueError("incompatible recording domains")
    v=routes(codes,settings)
    old=np.zeros_like(v)
    old[:n]=1.-v[:n]
    a=wide["A"]*v
    b=wide["b"]*v
    a[:,:n]+=base["A"]*old[:n]
    b[:n]+=base["b"]*old[:n]
    b[order[R.ENG,2]]+=settings["english"]
    b[order[R.HIN,2]]+=settings["hindi"]
    return dict(A=a,b=b,order=order,prior=np.float32(0.))


def read(name,batch,codes):
    path=OUT/(name+".npz")
    rec=json.loads(path.with_suffix(".json").read_text())
    if (rec["code"]!=sha(L.__file__) or rec["inputs"]!=batch.inputs or rec["refit"]
            or rec["weights"]!=sha(path) or rec["target_order"]!=codes.tolist()
            or rec["plan"]!=sha(W.PLAN)):
        raise ValueError("unrecognized fitted matrix "+name)
    with np.load(path,allow_pickle=False) as f:
        return dict(f),rec


def guarded(logits,order,val,masks):
    # Preserve caller-domain scores without a global boost on every
    # recorded style. New languages still compete against all 48 outputs.
    eng,hin=R.ENG,R.HIN
    k,j=order[eng,2],order[hin,2]
    raw=W.reduce(logits,order)
    raw[:,[eng,hin]]=-np.inf
    best=raw.argmax(1)
    top=raw[np.arange(len(raw)),best,None]
    left,right=np.asarray(list(product(GRID["english"],GRID["hindi"])),dtype="f").T
    ix=[0,1,3]
    a=np.maximum(logits[:,order[eng,ix]].max(1,keepdims=True),logits[:,k,None]+left)
    b=np.maximum(logits[:,order[hin,ix]].max(1,keepdims=True),logits[:,j,None]+right)
    first=((a>top)|((a==top)&(eng<best[:,None])))&((a>b)|((a==b)&(eng<hin)))
    second=(~first)&((b>top)|((b==top)&(hin<best[:,None])))
    pred=np.where(first,eng,np.where(second,hin,best[:,None]))
    counts=masks@(pred==val.y[:,None]).astype("f")
    violations=sum(np.maximum(0,v-counts[L.KEYS.index(k)]) for k,v in GOALS.items())
    merits=L.grade(counts)-.8*(left+right)
    i=int((merits-20000.*violations).argmax())
    return dict(score=float(merits[i]),english=float(left[i]),hindi=float(right[i]),
                counts=dict(zip(L.KEYS,map(int,counts[:,i]),strict=True)))


def search(base,wide,val,codes):
    old=val.x@base["A"]+base["b"]
    new=val.x@wide["A"]+wide["b"]
    masks=L.fair_mask(val)
    previous=np.pad(old,((0,0),(0,new.shape[1]-old.shape[1])))
    rows=[]
    for read,phone,domain,common in product((0.,.25,.5,.75,1.),(0.,.25,.5,.8),(0.,.35,.7,1.),(.55,.75,.9,1.,1.1,1.2)):
        mix=dict(read=read,phone=phone,domain=domain,common=common)
        v=routes(codes,mix)
        z=previous*(1.-v)+new*v
        proposal=guarded(z,wide["order"],val,masks)
        gaps={k:v-proposal["counts"][k] for k,v in GOALS.items() if v>proposal["counts"][k]}
        rows.append(dict(**mix,**proposal,gaps=gaps))
    rows.sort(key=lambda r:(sum(r["gaps"].values()),-r["score"]))
    return rows


def run(names,key):
    t=time.monotonic()
    batch=W.assemble(True,True,("natural","short"))
    d=batch.data
    val=d.select(d.valid)
    codes,_,order=W.partition(batch)
    base=anchor(batch)
    ref=L.evaluate(val,L.logits(val,base))
    print("development reference",ref,round(time.monotonic()-t,2),flush=True)
    all_rows=[]
    banks={}
    for name in names:
        wide,record=read(name,batch,codes)
        banks[name]=wide
        rows=search(base,wide,val,codes)
        for row in rows:
            row["source"]=name
        feasible=sum(not row["gaps"] for row in rows)
        print(name,feasible,rows[0],round(time.monotonic()-t,2),flush=True)
        all_rows.extend(rows)
    all_rows.sort(key=lambda r:(sum(r["gaps"].values()),-r["score"]))
    chosen=all_rows[0]
    wide=banks[chosen["source"]]
    merged=merge(base,wide,codes,chosen)
    pred=L.logits(val,merged)
    metrics=L.evaluate(val,pred)
    if any(metrics[k][0]!=v for k,v in chosen["counts"].items()):
        raise ValueError("fused decision mismatch")
    protected=val.select(val.origin=="protect")
    with np.load(F.WEIGHTS,allow_pickle=False) as old:
        final=merge(dict(old),wide,codes,chosen)
    audit=L.evaluate(protected,L.logits(protected,final))
    passed=not chosen["gaps"] and all(audit[k][0]>=GOALS[k] for k in ("eng","hin","script"))
    unseen=(val.origin=="protect")|np.isin(val.origin,("common","augmented","fleurs-natural","fleurs-short"))
    unseen_val=val.select(unseen)
    p=L.logits(unseen_val,final)
    # A uniform output temperature does not change any argmax. Calibrate on the
    # folds used for selection, without seeing the confirmation partitions.
    temp=np.geomspace(.5,2.,51)
    nll=[F.loss(pred[val.origin!="protect"],val.y[val.origin!="protect"],v) for v in temp]
    scale=float(temp[np.argmin(nll)])
    final["A"]/=scale
    final["b"]/=scale
    if not np.array_equal(L.logits(unseen_val,final).argmax(1),p.argmax(1)):
        raise ValueError("temperature changed a decision")
    print("chosen",chosen,"accepted",passed,flush=True)
    print("new",L.evaluate(unseen_val,p),"t",scale,"nll",min(nll),flush=True)
    details=dict(settings=chosen,eligible=passed,readout=metrics,parent_development=ref,
        targets=GOALS,retained=dict(before=L.prior(batch),after=L.evaluate(unseen_val,p)),
        before_refit_by_language=L.label_report(val,pred),after_refit_by_language=L.label_report(unseen_val,p),
        temperature=scale,nll=min(nll),code=sha(__file__),parent=sha(F.WEIGHTS),source=sha(L.__file__),
        inputs=batch.inputs,plan=sha(W.PLAN),evidence={name:sha(OUT/(name+".npz")) for name in names},
        reference=sha(F.CHOICE),top=all_rows[:10],codes=L.CODES)
    path=OUT/(key+".npz")
    with path.open("xb") as f:
        np.savez_compressed(f,**final)
    details["weights"]=sha(path)
    with path.with_suffix(".json").open("x") as f:
        json.dump(details,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("sources",nargs="+")
    a=p.parse_args()
    run(a.sources,a.name)
