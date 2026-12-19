"""Evaluate combinations of time-specific interruption logits before confirmation."""
from dataclasses import replace
from itertools import product
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from . import intent_transport as T, fixed_program as F, context_fit as E, echo_select as S
from .integrity import sha

OUT=T.WORK/"transfer"
STYLES={
    "parent":[("raw",(),.08,1.,True),("intent",(),.1,1.,True),("raw",(),.04,1.,False)],
    "fixed":[("raw",(4,),6.,8.,True),("raw",(1,4),.1,40.,False),("raw",(1,5),1.,40.,True),
             ("intent",(4,),6.,1.,True),("intent",(0,3,5),1.,1.,False),("raw",(0,3,5),1.,40.,False),
             ("raw",(0,3,5),1.,8.,True),("raw",(3,),.1,1.,False),("raw",(1,3,4,5),6.,8.,True)],
    "live":[("live",(1,5),1.,40.,False),("complete",(3,),.1,1.,False),("acoustic",(1,4),1.,40.,False),
            ("live",(),.01,1.,True),("live",(0,3,5),1.,40.,False),("complete",(0,3,5),1.,40.,False),
            ("acoustic",(0,3,5),1.,40.,False),("live",(1,4),1.,8.,True),("sparse",(3,),.1,1.,False)],
    "timed":[("complete",(1,3),1.,8.,True),("complete",(0,3,5),1.,40.,False),
             ("complete",(),.04,1.,False),("complete",(4,),6.,8.,True)]}


def calibration(name):
    fit={n:T.activation(n) for n in T.ANCHORS}
    if name=="live":
        return fit
    anchored=F.groups("fit")
    valid=F.groups()
    if set(v for _,_,ids in anchored.values() for v in ids)&set(v for _,_,ids in valid.values() for v in ids):
        raise ValueError("a development trial is also in training")
    return anchored


def evaluation(name):
    params,settings=S.read()
    candidates={}
    if name=="live":
        for k in T.VALID:
            candidates[k]=(T.activation(k),E.read("live-"+k))
    else:
        candidates={k:(g,echo) for k,(g,echo,_) in F.groups().items()}
    old={k:d for k,(d,_) in candidates.items()}
    new={}
    for k,(d,g) in candidates.items():
        selected=g.active&(E.predict(g,params,**settings)>=.5)
        new[k]=replace(d,veto=selected)
    return old,new


def learn(training,ms,spec):
    style,blocks,reg,scale,balanced=spec
    cols=T.inputs(style,blocks)
    if set(training)==set(T.ANCHORS):
        stats=T.moments(training,ms,cols,balance=balanced)
        return T.solve(stats,reg/scale,scale)
    return F.projection(training,ms,cols,reg,scale,balanced)


def feature_bank(training,ms,versions,quantiles):
    inputs={k:v if isinstance(v,T.Frame) else v[0] for k,v in training.items()}
    w=np.column_stack([learn(training,ms,v) for v in versions])
    negatives=[]
    for d in inputs.values():
        ix=d.at(ms)&d.holdout&~d.y&d.active&d.aligned
        negatives.append(d.x[ix]@w[:-1]+w[-1])
    cut=np.percentile(np.vstack(negatives),quantiles,axis=0)
    n=len(versions)
    # Fix the action boundary at .5. The scalar slope controls score spread.
    w=np.tile(w,(1,len(quantiles)))
    w[-1]-=cut.ravel()
    w=(w*9.).astype("f")
    params=[dict(style=versions[j],q=float(q),cut=float(cut[i,j])) for i,q in enumerate(quantiles) for j in range(n)]
    return w,params


def first(d,ms,w):
    # The earliest eligible read in each episode. An intentionally missing
    # waveform or silent reference is always scored by the unedited path.
    pos=np.flatnonzero(d.at(ms))
    ok=np.where(d.active[pos,None],d.x[pos]@w[:-1]+w[-1]>=0,d.prior[pos,None])&~d.veto[pos,None]
    result=np.full((d.size,w.shape[1]),len(d.y),np.int32)
    np.minimum.at(result,d.group[pos],np.where(ok,pos[:,None],len(d.y)))
    return result


def projected_counts(d,firsts,seconds):
    """Count both routes but charge each trial to its first stopping decision."""
    n=len(d.y)
    y=np.r_[d.y,False]
    good=y&np.r_[d.aligned,False]
    wrong=y&~good
    ack=np.r_[~d.y,False]
    prior=np.r_[d.early_wrong,False]
    a,b=firsts,seconds
    x,y=a<n,b<n
    # Fixed onset has exactly one read per time. A matrix product counts
    # the recovery at 800 ms for each early/late threshold pair.
    if d.name not in T.VALID:
        r=good[a].sum(0)[:,None]+(~x).T.astype("f")@good[b].astype("f")
        f=ack[a].sum(0)[:,None]+(~x).T.astype("f")@ack[b].astype("f")
        return (r,f,good[a].sum(0)[:,None],ack[a].sum(0)[:,None],
                good[b].sum(0)[None,:],ack[b].sum(0)[None,:])
    # Most groups have a single possible origin. Use the observed time
    # order for re-triggered speech, including actions before the labeled onset.
    out=np.zeros((6,a.shape[1],b.shape[1]),np.int32)
    for j in range(0,len(a),24):
        u=a[j:j+24,:,None]
        v=b[j:j+24,None,:]
        z=np.minimum(u,v)
        out[0]+=good[z].sum(0,dtype=np.int32)
        out[1]+=ack[z].sum(0,dtype=np.int32)
        out[2]+=wrong[z].sum(0,dtype=np.int32)
        out[3]+=prior[z].sum(0,dtype=np.int32)
        out[4]+=(good[z]&(u<v)).sum(0,dtype=np.int32)
        out[5]+=(ack[z]&(u<v)).sum(0,dtype=np.int32)
    return out


def original(g):
    fire=g.prior&~g.veto
    if g.name in T.VALID:
        return T.counts(g,fire)
    first,second,both=F.summary(g,fire)
    return np.asarray([*both,*first,*second])


def assess(d,l,r):
    return projected_counts(d,first(d,500,l),first(d,800,r))


def actual(d,w):
    logit=T.projection(d,w)
    fire=np.where(d.active,logit>=0,d.prior)&~d.veto
    if d.name in T.VALID:
        return T.counts(d,fire)
    a,b,c=F.summary(d,fire)
    return np.asarray([*c,*a,*b])


def choose(name,early,late,old,dev):
    n,m=early[0].shape[1],late[0].shape[1]
    quality=np.zeros((n,m))
    eligible=np.ones((n,m),bool)
    protected=np.ones_like(eligible)
    strict=np.ones_like(eligible)
    delta=np.zeros((6,n,m))
    worst=np.full((n,m),1e6)
    records={}
    for k,d in dev.items():
        stats=assess(d,early[0],late[0])
        records[k]=stats
        base=original(old[k])
        tp,fp=stats[0]-base[0],stats[1]-base[1]
        eligible&=(tp>=0)&(fp<=0)
        if k in ("play-room","echo","pure"):
            protected&=(fp<=0)
        elif k.startswith("hive-") or k in ("synthetic","device","partner"):
            protected&=(tp>=0)&(fp<=0)
        for j in range(len(base)):
            delta[j]+=stats[j]-base[j]
        if name=="live":
            wrong,before,first_hit=(stats[j]-base[j] for j in (2,3,4))
            strict&=(wrong<=0)&(before<=0)
            score=tp-.75*fp-.95*wrong-.25*before+.2*first_hit
            score-=2*np.maximum(0,-tp)+1.8*np.maximum(0,fp)+1.2*np.maximum(wrong,0)
        else:
            first_hit,first_false,recover,again=(stats[j]-base[j] for j in (2,3,4,5))
            strict&=(first_hit>=0)&(first_false<=0)&(recover>=0)&(again<=0)
            score=tp-.75*fp+.18*first_hit-.17*first_false
            score-=2.*np.maximum(-tp,0)+2*np.maximum(fp,0)+.4*np.maximum(-first_hit,0)+.4*np.maximum(first_false,0)
        if k not in ("play-room","echo","pure"):
            worst=np.minimum(worst,score)
        quality+=score
    quality+=worst*.8
    if name=="live":
        early_good=delta[4]>=0
        limits=[eligible&strict&early_good,eligible&strict,eligible&early_good,eligible,protected]
    else:
        limits=[eligible&strict,eligible&(delta[2]>=0)&(delta[3]<=0),eligible,protected]
    decisions=[]
    print("levels",name,[int(v.sum()) for v in limits],flush=True)
    for limit in limits:
        if not limit.any():
            continue
        i,j=np.unravel_index(np.argmax(np.where(limit,quality,-1.e12)),limit.shape)
        w=np.stack([early[0][:,i],late[0][:,j]],1)
        result={k:actual(d,w).tolist() for k,d in dev.items()}
        for k,v in result.items():
            if v!=[int(r[i%r.shape[0],j%r.shape[1]]) for r in records[k][:len(v)]]:
                raise ValueError("count mismatch")
        decisions.append(dict(value=round(float(quality[i,j]),3),index=[int(i),int(j)],early=early[1][i],
                              late=late[1][j],counts=result,delta=delta[:,i,j].astype(int).tolist()))
    return decisions


def screen(name):
    if name not in ("fixed","live"):
        raise ValueError("unknown schedule")
    train=calibration(name)
    old,dev=evaluation(name)
    versions=STYLES["parent"]+STYLES["fixed"]+STYLES["live" if name=="live" else "timed"]
    left=np.array([94,95,96,97,97.5,98,98.5,99,99.25,99.5,99.7,99.9])
    right=np.array([91,92,93,94,95,96,97,97.5,98,98.5,99,99.5])
    early=feature_bank(train,500,versions,left)
    late=feature_bank(train,800,versions,right)
    print(name,"assembled",early[0].shape,flush=True)
    options=choose(name,early,late,old,dev)
    print("base",{k:original(d).tolist() for k,d in old.items()},flush=True)
    for i,rec in enumerate(options):
        print(i,rec["early"],rec["late"],rec["delta"],rec["counts"],flush=True)
    files=[__file__,"training/model/intent_transport.py","training/model/fixed_program.py",
           "training/model/live_program.py",str(S.PATH),str(S.PATH.with_suffix(".json"))]
    output=OUT/(name+"-screen.json")
    result=dict(options=options,base={k:original(d).tolist() for k,d in old.items()},code={p:sha(p) for p in files})
    with output.open("x") as f:
        json.dump(result,f,indent=2)


def readout(name,index):
    path=OUT/(name+"-screen.json")
    result=json.loads(path.read_text())
    if any(sha(p)!=v for p,v in result["code"].items()):
        raise ValueError("changed input")
    config=result["options"][index]
    train=calibration(name)
    weights=[]
    for ms,key in ((500,"early"),(800,"late")):
        entry=config[key]
        w=learn(train,ms,entry["style"])
        w[-1]-=entry["cut"]
        weights.append(w*9.)
    chosen=np.column_stack(weights).astype("f")
    _,dev=evaluation(name)
    for k,d in dev.items():
        if config["counts"][k]!=actual(d,chosen).tolist():
            raise ValueError("projection drift")
    return chosen


if __name__=="__main__":
    import sys
    screen(sys.argv[1])
