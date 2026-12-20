"""Check an accuracy correction at the second read of a pause.

The first score and hidden states are cached within this pause, never across
speakers. Move only deadlines the existing second read has already scheduled
before the next read. No extra inference, continuation input or fixed hold.
"""
from itertools import product
import json
import numpy as np

from model import turn_pair as P
from model.integrity import sha
import turn_credit as C
import turn_value as V


def load():
    path = P.OUT/"paired.npz"
    m = json.loads(path.with_suffix(".json").read_text())
    if (m["code"]!=sha(P.__file__) or m["reader"]!=sha(P.M.__file__) or
            m["sha"]!=sha(path) or m["parent"]!=sha(P.M.F.P.PARENT)):
        raise ValueError("changed weights or training source")
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def subset(d,live):
    now = 480 if live else 500
    due = P.deadline(d.finish)
    return np.flatnonzero((due[:,0]>now)&(due[:,1]<=800)&(d.until>now))


def states(d,ids):
    z = P.M.features(d.x[ids,:2],d.finish[ids,:2].astype(float))
    return P.features(z[:,0],z[:,1])


def scores(y):
    # Favor true finishes and avoid moving a decision earlier if doing
    # so risks an additional cut or there is little evidence of an ending.
    return np.stack([y[:,0,j]-risk*y[:,1,j]-early*y[:,2,j]
                     for j,risk,early in HEADS],axis=1)


HEADS = list(product(range(len(P.REG)), (0.,1.,2.), (0.,1.)))
LEVELS = [.01,.05,.10,.20,.30]
STEPS = [32,64,96,160]


def calibration(f):
    oof = scores(f["held"])
    levels = np.array(LEVELS)
    lower,upper = np.quantile(oof,levels,axis=0),np.quantile(oof,1-levels,axis=0)
    return lower,upper


def changes(value,at,low,high,live):
    # Move toward the next read when the model is least confident, or
    # advance confident decisions. Otherwise keep the original deadline.
    now = 480 if live else 500
    rule = np.array(list(product(range(len(HEADS)),range(len(LEVELS)),STEPS)))
    j,q,step = rule.T
    later = np.where(value[:,j] <= low[q,j],np.minimum(800,at[:,None]+step),at[:,None])
    sooner = np.where(value[:,j] >= high[q,j],np.maximum(now,at[:,None]-step),at[:,None])
    return rule,later,sooner


def points(d,ids,at,live):
    valid = at<d.until[ids,None]
    elapsed = at+d.offset[ids,None]
    sent = valid & (elapsed<d.limit[ids,None])
    end = d.label[ids,None]==1
    mid = d.label[ids,None]==0
    missed = end&~sent
    delay = np.where(missed,1504 if live else 1500,elapsed)
    return np.stack([(mid&sent).sum(0),missed.sum(0),((d.label[ids,None]<0)&valid).sum(0),
                     -(end&(delay<=500)).sum(0),(end*delay).sum(0)],axis=1)


def compare(d,live,ids,old,pred,limits):
    rule,later,sooner = changes(scores(pred),old[ids],*limits,live)
    before = points(d,ids,old[ids,None],live)
    a,b = [points(d,ids,at,live)-before for at in (later,sooner)]
    return rule, a[:,None]+b[None,:]


def apply(d,live,w,limits,late,early):
    old = C.base(d,live)
    ids = subset(d,live)
    pred = P.predict(states(d,ids),w)
    _,a,b = changes(scores(pred),old[ids],*limits,live)
    edited = old.copy()
    edited[ids] = a[:,late]+b[:,early]-old[ids]
    return old,edited


def train_data(f):
    n = len(f["pause"])
    return V.Calls(None,None,f["pause"],np.zeros(n),f["pause"],f["end"].astype(int),f["session"])


def main():
    f = load()
    limits = calibration(f)
    rule,train = compare(train_data(f),False,f["ids"],f["at"],f["held"],limits)
    # Both changes use the same learned score. Disjoint tails guarantee
    # that each row changes at most once.
    same = rule[:,0,None]==rule[None,:,0]
    passed = same & (train[:,:,0]<0) & (train<=0).all(2)
    report = dict(source=sha(__file__),fit=sha(P.OUT/"paired.npz"),
                  possible=int(same.sum()),training_pass=int(passed.sum()))
    print(report)
    full = V.checked()
    configurations = {}
    for live in (True,False):
        total = 0
        for name in full:
            d = full[name] if live else C.nominal(name)
            ids = subset(d,live)
            old = C.base(d,live)
            pred = P.predict(states(d,ids),f["w"])
            _,delta = compare(d,live,ids,old,pred,limits)
            passed &= (delta<=0).all(axis=2)
            total = total+delta
            configurations[live,name] = d
        report["adaptive" if live else "nominal"] = dict(passed=int(passed.sum()))
        print(live,"retained",int(passed.sum()),flush=True)
    chosen = np.argwhere(passed)
    if len(chosen):
        idx = min(chosen,key=lambda r:tuple(train[tuple(r)][[0,4]]))
        a,b = map(int,idx)
        print("candidate",rule[a],rule[b],train[a,b])
        report["rule"] = [rule[a].tolist(),rule[b].tolist()]
        for live in (True,False):
            sets = {n:d for (clock,n),d in configurations.items() if clock==live}
            result = report["adaptive" if live else "nominal"]
            for name,d in {**sets,"pooled":V.combine(sets)}.items():
                old,new = apply(d,live,f["w"],limits,a,b)
                if live:
                    measure = lambda t: V.metrics(d,t)
                else:
                    rows = P.M.F.Replay(d.limit/1000,d.label==1,None,d.calls)
                    measure = lambda t: P.M.F.T.measurement(rows,t)
                result[name] = dict(before=measure(old),after=measure(new))
            print(result["pooled"])
    with (P.OUT/"result.json").open("x") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    main()
