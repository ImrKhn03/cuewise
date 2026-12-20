"""Fit the cost of replying at each read on the frozen Full graph.

Compare answering on this packet with the *result of later decisions* on
training audio. Use a closed-form solve for each of four successive reads.
Only finish confidence, pooled and finish hidden states enter the model.
"""
import json
from pathlib import Path
import numpy as np
from . import turn_finish as F
from .integrity import sha

OUT = F.OUT.parent / "value"
CLOCK = np.array([200,500,800,1200])
COSTS = (400,600,800,1000,1250,1500,1750,2000,2500,3000,4000,5000,6500)
PENALTIES = (.1, 1., 10.)
MISS = (0.,500.)


def features(x, p):
    # Bound the contribution of a saturated logit.
    return np.concatenate([x,np.asarray(p)[...,None], np.clip(F.logit(p),-5,5)[...,None]], axis=-1)


def training():
    pool = []
    for name, rows in F.A.splits().items():
        if name.startswith("train-"):
            d,ids,j,x = F.extract(name,rows)
            state = np.full((*d.scores.shape, x.shape[1]),np.nan)
            state[ids,j] = x
            pool.append((features(state,d.scores),d.scores,d.end,d.pause*1000,d.session))
    return tuple(np.concatenate(v) for v in zip(*pool))


def advantage(end, pause_ms, now, future, cost, miss):
    # Positive when deciding now reduces loss. A caller who resumes at
    # the deadline preempts it. There is no training reward on inevitable cuts.
    muted = future >= pause_ms[:,None]
    saved = np.where(muted, 1500.+miss, future) - now
    return np.where(end[:,None], saved, -cost*muted)


def solve(x, y, penalty):
    (z,), (mean, scale) = F.P.standardize(x)
    z = np.column_stack((z, np.ones(len(z))))
    diag = np.full(z.shape[1], float(penalty)*len(z))
    diag[-3:-1] *= .01
    diag[-1] = 0.
    w = np.linalg.solve(z.T@z + np.diag(diag), z.T@y)
    return np.vstack((w[:-1]/scale[:,None], w[-1] - (mean/scale)@w[:-1]))


def fit(x, end, pause, costs=COSTS, penalties=PENALTIES, misses=MISS):
    rows = len(x)
    configs, weights = [], []
    for penalty in penalties:
        specs = [(cost, miss, penalty) for miss in misses for cost in costs]
        configs.extend(specs)
        cost, miss, _ = np.asarray(specs).T
        future = np.full((rows,len(specs)),1500.)
        edits = []
        for j in range(3,-1,-1):
            now = CLOCK[j]
            present = pause > now
            a = x[present,j]
            if not np.isfinite(a).all():
                raise ValueError("invalid feature window")
            y = advantage(end[present], pause[present], now, future[present], cost, miss)
            w = solve(a,y/1000.,penalty)
            edits.append(w)
            future[present] = np.where(a@w[:-1]+w[-1] >= 0, now, future[present])
        weights.append(np.stack(edits[::-1]))
    return np.concatenate(weights,axis=2), np.array(configs)


def margins(x,w):
    return np.stack([a@b[:-1]+b[-1] for a,b in zip(x.transpose(1,0,2),w,strict=True)],axis=1)


def decide(m, reads, ceiling=1500):
    # NaN represents no read. Short-circuit on the first positive decision.
    return np.where(m>=0,np.array(reads)[None,:,None],ceiling).min(axis=1)


def main():
    x, p, end, pause, groups = training()
    w, specs = fit(x,end,pause)
    folds = F.P.folds(groups)
    held = np.full((len(x),len(specs)),np.nan)
    for i in np.unique(folds):
        keep = folds!=i
        model,_ = fit(x[keep],end[keep],pause[keep])
        held[~keep] = decide(margins(x[~keep],model),CLOCK)
    if not np.isfinite(held).all():
        raise ValueError("missing OOF results")
    OUT.mkdir(exist_ok=True)
    path = OUT/"solve.npz"
    with path.open("xb") as f:
        np.savez(f,w=w,specs=specs,held=held,p=p,end=end,pause=pause,sessions=groups)
    meta = dict(training_pauses=len(x), conversations=len(set(groups)), weights=sha(path),
                parent=sha(F.P.PARENT), source=sha(__file__), extractor=sha(F.__file__))
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


if __name__ == "__main__":
    main()
