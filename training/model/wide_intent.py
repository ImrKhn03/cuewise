"""Time-specific interruption readouts from held-conversation calibration.

A VAD onset can be wrong even when a real interruption occurs later. The
closed-form solves distinguish these mistakes from aligned interruptions,
short acknowledgments, and speech that started before the labeled caller.
Each predictor is a single additive projection of existing shared features
and a small set of second-order products. No extra encoder pass is needed.
"""
import argparse
from dataclasses import replace
from itertools import product
import json
import time

import numpy as np

from . import live_choice as L, overlap_transport as O, intent_transport as T
from .integrity import sha
from wide_sources import PLAN,WORK

N=len(T.COLUMNS)
TRI=np.triu_indices(N)
ABS=np.arange(T.LENGTH,T.LENGTH+N)
CROSS=np.arange(ABS[-1]+1,ABS[-1]+1+len(TRI[0]))
D=T.LENGTH+N+len(CROSS)
OUT=WORK/"intent"
HIDDEN={"none":(),"front":(4,),"end":(0,),"long":(3,5),"both":(1,4)}
SPECS=(
    ("intent","front",False,False),("intent","both",False,True),("base","none",True,True),
    ("base","front",True,True),("base","both",False,False),("full","none",True,True),
    ("full","end",False,True),("full","front",True,False),("full","long",False,False),
    ("full","none",False,False),("base","long",False,False))
SLOPES=(.04,.4,4.)
PENALTIES=(0.,.5,2.)
BLEND=(0.,.4,.75)
SCHEDULE={500:(.995,.9875,.975,.96,.94),800:(.99,.975,.96,.94,.92,.90)}


def expanded(x):
    if x.ndim!=2 or x.shape[1]!=T.LENGTH or not np.isfinite(x).all():
        raise ValueError("unknown acoustic read")
    s=x[:,:N]
    pair=s[:,TRI[0]]*s[:,TRI[1]]
    return np.column_stack((x,np.abs(s),pair)).astype("f")


def data(name,echo=None):
    if name not in ("fixed","live"):
        raise ValueError("unknown onset")
    previous=L.read(O.OUT/(name+".npz"))
    parent=np.zeros((D+1,2),"f")
    parent[:T.LENGTH]=previous[:-1]
    parent[-1]=previous[-1]
    old=O.calibration(name)
    train={k:(v if name=="live" else v[0]) for k,v in old.items()}
    _,valid=O.evaluation(name)
    sound=dict()
    if echo is not None:
        if name=="live":
            sound={k:O.E.read("live-"+k) for k in valid}
        else:
            sound={k:g for k,(v,g,_) in O.F.groups().items()}
        valid={k:replace(v,veto=g.active&(O.E.predict(g,echo[0],**echo[1])>=.5))
               for k,v in valid.items() for g in [sound[k]]}
    def prepare(v):
        if v.group.size and np.any(v.group[1:]<v.group[:-1]):
            raise ValueError("not in event order")
        return replace(v,x=expanded(v.x))
    return {k:prepare(v) for k,v in train.items()},{k:prepare(v) for k,v in valid.items()},parent


def features(spec,live):
    style,block,absolute,cross=spec
    ids={"intent":list(range(7,17)),"base":[0,1,2,*range(7,17)],
         "full":list(range(N if live else 17))}[style]
    f=ids.copy()
    for k in HIDDEN[block]:
        j=N+T.WIDTH*k
        f.extend(range(j,j+T.WIDTH))
    if absolute:
        f.extend(ABS[ids])
    if cross:
        ok=np.isin(TRI[0],ids)&np.isin(TRI[1],ids)
        f.extend(CROSS[ok])
    return np.array(f,int)


def calibrate(train,ms,penalty):
    arr=[]
    for k,d in train.items():
        if (k!=d.name or k.split("-")[0] not in T.ANCHORS or
                (k not in T.ANCHORS and k not in {v+"-"+s for v in T.ANCHORS for s in O.F.MODES})):
            raise ValueError("unexpected training partition")
        selected=d.at(ms)&~d.holdout&d.active
        if not penalty:
            selected&=d.aligned
        y=d.y[selected]&d.aligned[selected]
        w=np.where(d.aligned[selected],1.,penalty)
        if not y.any() or y.all() or np.any(w<=0):
            raise ValueError("lack of class support")
        for label in (True,False):
            ix=y==label
            w[ix]/=w[ix].sum()
        arr.append((d.x[selected],y,w))
    x=np.vstack([r[0] for r in arr])
    label=np.concatenate([r[1] for r in arr])
    w=np.concatenate([r[2] for r in arr])
    w/=w.sum()
    return x,label,w


def all_solves(data,ix,ridge):
    x,y,w=data
    a=x[:,ix].astype("d")
    m=w@a
    inv=np.maximum(.025,np.sqrt(w@(a-m)**2))**-1
    z=(a-m)*inv
    cov=(z.T*w)@z
    rhs=z.T@(w*y)
    penalty=np.select((ix<N,ix<T.LENGTH,ix<T.LENGTH+N),(.12,1.,.35),default=1.0)
    out=np.zeros((D+1,len(ridge)),"d")
    for j,reg in enumerate(ridge):
        beta=np.linalg.solve(cov+np.diag(reg*penalty),rhs)*inv
        out[ix,j]=beta
        out[-1,j]=w@y-m@beta
    return out


def score(d,weights):
    return d.x@weights[:-1]+weights[-1]


def create(train,ms,reference,live):
    columns=[]
    params=[]
    for penalty in (PENALTIES if live else (0.,)):
        fit=calibrate(train,ms,penalty)
        for spec in SPECS:
            ix=features(spec,live)
            block=all_solves(fit,ix,SLOPES)
            columns.append(block)
            for reg in SLOPES:
                params.append(dict(spec=spec,penalty=penalty,reg=reg))
    w=np.column_stack(columns).astype("f")
    val=np.vstack([d.x[d.at(ms)&d.holdout&d.active] for d in train.values()])
    truth=np.concatenate([(d.y&d.aligned)[d.at(ms)&d.holdout&d.active] for d in train.values()])
    z=val@w[:-1]+w[-1]
    center=z.mean(0)
    scale=2./np.maximum(.03,z.std(0))
    w[-1]-=center
    w*=scale
    candidates=[reference[:,None]]
    conf=[dict(parent=True)]
    for mix in BLEND:
        v=w*(1.-mix)+reference[:,None]*mix
        cut=np.quantile(val[~truth]@v[:-1]+v[-1],SCHEDULE[ms],axis=0)
        for q,shift in zip(SCHEDULE[ms],cut,strict=True):
            shifted=v.copy()
            shifted[-1]-=shift
            candidates.append(shifted)
            conf.extend(dict(**c,mix=mix,q=q) for c in params)
    result=np.column_stack(candidates).astype("f")
    if (not live and (np.any(result[17:N]) or np.any(result[ABS[17:]])
                      or np.any(result[CROSS[(TRI[0]>=17)|(TRI[1]>=17)]]))):
        raise ValueError("fixed projection uses adaptive-only evidence")
    return result,conf


def subset(d,rows,live):
    if rows.shape!=(len(d.x),):
        raise ValueError("wrong subset")
    ids,inv=np.unique(d.group[rows],return_inverse=True)
    kwargs={k:getattr(d,k)[rows] for k in ("x","y","ms","aligned","early_wrong","holdout","prior","active","veto","route")}
    return replace(d,name="synthetic" if live else "held",group=inv,size=len(ids),**kwargs)


def firsts(d,w,ms):
    valid=d.at(ms)
    pos=np.flatnonzero(valid)
    raw=d.x[valid]@w[:-1]+w[-1]
    ok=np.where(d.active[valid,None],raw>=0,d.prior[valid,None])&~d.veto[valid,None]
    sentinel=len(d.y)
    result=np.full((d.size,w.shape[1]),sentinel,np.int32)
    np.minimum.at(result,d.group[pos],np.where(ok,pos[:,None],sentinel))
    return result


def paired(d,a,b):
    # A score specific to a single deadline is independent of the other cut.
    views=O.projected_counts(d,a,b)
    return np.stack(np.broadcast_arrays(*views))


def ratings(stats,ref,live):
    # Works on a vector of per-source differences or a pairwise matrix.
    delta=[np.asarray(a,dtype=float)-float(b) for a,b in zip(stats,ref)]
    hit,false,x,y,early=delta[:5]
    if live:
        utility=hit-1.5*false-1.25*x-.6*y+.16*early-.12*delta[5]
        bad=np.maximum(-hit,0)+1.6*np.maximum(false,0)+np.maximum(x,0)+np.maximum(y,0)
        bad+=.15*(np.maximum(-early,0)+np.maximum(delta[5],0))
    else:
        late,second=delta[4:]
        utility=hit-1.6*false+.18*x-.28*y+.1*late-.12*second
        bad=np.maximum(-hit,0)+1.5*np.maximum(false,0)+.1*(np.maximum(-x,0)+np.maximum(y,0))
        bad+=.1*(np.maximum(-late,0)+np.maximum(second,0))
    return utility,bad


def frontier(train,valid,columns,live,width):
    # First select on training speakers left out of every solve. Keep an
    # additional frontier for the earlier development recordings as guards.
    groups={**{"held:"+k:subset(d,d.holdout,live) for k,d in train.items()},**valid}
    ranks=[np.zeros(v.shape[1]) for v in columns]
    guards=[np.zeros_like(v) for v in ranks]
    violations=[np.zeros_like(v) for v in ranks]
    for k,d in groups.items():
        a,b=[firsts(d,w,ms) for w,ms in zip(columns,(500,800))]
        for j,(left,right) in enumerate(((a,b[:,:1]),(a[:,:1],b))):
            v=paired(d,left,right)
            values=v.reshape((len(v),-1))
            gains,bad=ratings(values,values[:,0],live)
            if k.startswith("held:"):
                ranks[j]+=gains-.35*bad
            else:
                guards[j]+=gains
                violations[j]+=bad
    selected=[]
    for held,guard,penalty in zip(ranks,guards,violations):
        def first(v):
            return np.argsort(-v,kind="stable")[:width].tolist()
        s=sorted({0,*first(held),*first(held+guard-penalty),*first(guard-4*penalty),*first(guard)})
        selected.append(np.asarray(s))
    return groups,selected,ranks


def evaluate(train,valid,banks,live,width=22):
    columns=[bank[0] for bank in banks]
    groups,selected,independent=frontier(train,valid,columns,live,width)
    print("frontier",*[len(s) for s in selected],flush=True)
    w=[v[:,s] for v,s in zip(columns,selected)]
    shape=(w[0].shape[1],w[1].shape[1])
    hold=np.zeros(shape)
    guard=np.zeros(shape)
    failures=np.zeros(shape)
    early=np.zeros(shape)
    confirmed={}
    for k,d in groups.items():
        v=paired(d,firsts(d,w[0],500),firsts(d,w[1],800))
        u,bad=ratings(v,v[:,0,0],live)
        if k.startswith("held:"):
            hold+=u-.3*bad
        else:
            guard+=u
            failures+=bad
            early+=v[4 if live else 2]-v[4 if live else 2,0,0]
        confirmed[k]=v
    valid_pair=(failures==0)&(hold>=0)&(early>=0)&(guard>=0)
    merit=hold+.8*guard
    if not valid_pair[0,0]:
        raise ValueError("parent excluded")
    i,j=np.unravel_index(np.where(valid_pair,merit,-np.inf).argmax(),shape)
    summary={k:dict(parent=v[:,0,0].tolist(),chosen=v[:,i,j].tolist()) for k,v in confirmed.items()}
    best=np.column_stack([w[0][:,i],w[1][:,j]])
    record=dict(n=[int(c.shape[1]) for c in columns],after=[int(k) for k in shape],eligible=int(valid_pair.sum()),
                holdout=float(hold[i,j]),gain=float(guard[i,j]),summary=summary,
                settings=[bank[1][s[t]] for bank,s,t in zip(banks,selected,(i,j))])
    return best,record


def pack(w):
    if w.ndim!=2 or w.shape[0]!=D+1 or not np.isfinite(w).all():
        raise ValueError("invalid projection")
    q=np.zeros((N,N,w.shape[1]),"f")
    q[TRI[0],TRI[1]]=w[CROSS]
    return dict(w=np.vstack([w[:T.LENGTH],w[-1]]).astype("f"),absolute=w[ABS].astype("f"),cross=q)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("fixed","live"))
    p.add_argument("--name")
    p.add_argument("--width",type=int,default=22)
    args=p.parse_args()
    live=args.mode=="live"
    t=time.monotonic()
    train,valid,parent=data(args.mode)
    print("loaded",len(train),len(valid),round(time.monotonic()-t,1),flush=True)
    banks=[]
    for j,ms in enumerate((500,800)):
        banks.append(create(train,ms,parent[:,j],live))
        print("created",ms,len(banks[-1][1]),round(time.monotonic()-t,1),flush=True)
    best,record=evaluate(train,valid,banks,live,args.width)
    print(record["settings"],record["holdout"],record["gain"],record["eligible"],flush=True)
    for k,v in record["summary"].items():
        print(k,v["parent"],v["chosen"])
    if args.name:
        OUT.mkdir(exist_ok=True,parents=True)
        key=OUT/(args.name+".npz")
        with key.open("xb") as f:
            np.savez_compressed(f,**pack(best))
        record.update(plan=sha(PLAN),code=sha(__file__),weights=sha(key),parent=sha(O.OUT/(args.mode+".npz")),
                      mode=args.mode)
        with key.with_suffix(".json").open("x") as f:
            json.dump(record,f,indent=2)


if __name__=="__main__":
    main()
