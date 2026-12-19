"""Paired 500/800 ms readout corrections from training calls only.

Each fit uses fixed acoustic features. Count only the earliest stop across all
speech restarts. Do not spend the independent evaluation on model selection.
"""
from dataclasses import replace
from itertools import product
import json
import numpy as np

from . import wide_margin as M
from .integrity import sha

I = M.I
OUT = I.OUT / "deadlines.npz"
TIMES = (500, 800)


def examples(train, w, step):
    arrays = []
    for name, d in train.items():
        if name not in I.T.ANCHORS or name != d.name:
            raise ValueError("expected training calls")
        x = d.x[:, :I.T.LENGTH]
        other = I.firsts(replace(d, x=x), w[:, [1-step]], TIMES[1-step])[:, 0]
        ix = np.flatnonzero(d.at(TIMES[step]) & ~d.holdout & d.active & ~d.veto)
        eligible = other[d.group[ix]] > ix
        arrays.append((x[ix], d.y[ix] & d.aligned[ix], d.aligned[ix], eligible,
                       np.full(len(ix), len(arrays))))
    return [np.concatenate(parts) for parts in zip(*arrays)]


def bank(train, w, step):
    x, y, aligned, eligible, source = examples(train, w, step)
    parent = w[:, step].astype("d")
    score = x @ parent[:-1] + parent[-1]
    sign = 2*y.astype("d") - 1
    blocks = [(), (0,), (1,), (2,), (3,), (4,), (5,), (0,4), (1,5), (2,4)]
    deltas, recipes = [], []
    for risk, penalty in ((False, .3), (True, .3), (True, 1.25)):
        mass = np.where(aligned, 1., penalty)
        if risk:
            # Downweight reads after a stop on the other branch, without
            # assuming those reads are unreachable after the joint edit.
            mass *= np.where(eligible, 1., .15)
        mass /= np.bincount(2*source+y, weights=mass)[2*source+y]
        mass /= mass.sum()
        for selected in blocks:
            ids = np.r_[0:I.N] if not selected else np.concatenate(
                [np.arange(I.N), *(I.N+j*I.T.WIDTH+np.arange(I.T.WIDTH) for j in selected)])
            a = x[:, ids].astype("d")
            center = mass @ a
            inv = 1./np.maximum(.025, np.sqrt(mass @ (a-center)**2))
            z = (a-center)*inv
            cov = (z.T*mass) @ z
            # Two signed margin repairs, and a local correction near the
            # action boundary where threshold errors cost the most.
            target = np.column_stack([sign * np.clip(m-sign*score, 0., 3.) for m in (.4, 1.8)]
                                     + [sign * np.exp(-np.abs(score)/.7)])
            rhs = z.T @ (mass[:, None]*target)
            for ridge in (.05, .6, 5.):
                beta = np.linalg.solve(cov+ridge*np.eye(len(ids)),rhs)*inv[:, None]
                v = np.zeros((len(parent), 3))
                v[ids] = beta
                v[-1] = mass @ target - center @ beta
                deltas.extend(v.T)
                recipes.extend(dict(blocks=selected, risk=risk, penalty=penalty, ridge=ridge, target=j)
                               for j in range(3))
    choices = [parent[:, None]]
    specs = [dict(parent=True)]
    for scale, bias in product((.25, .65, 1.4), (-.2, -.1, -.04, 0., .04, .1, .2)):
        v = parent[:, None] + scale*np.column_stack(deltas)
        v[-1] += bias
        choices.append(v)
        specs.extend(dict(**s, scale=scale, bias=bias) for s in recipes)
    return np.column_stack(choices).astype("f"), specs


def first(d, w, j):
    # Matrix scores in batches. Skip work on inactive groups.
    return np.column_stack([I.firsts(d, w[:, i:i+512], TIMES[j]) for i in range(0, w.shape[1], 512)])


def metrics(d, z, early):
    y = np.r_[d.y, False]
    hit = y & np.r_[d.aligned, False]
    ack = np.r_[~d.y, False]
    return np.array([v[z].sum(0) for v in (hit, ack, y & ~hit, np.r_[d.early_wrong, False])]
                    + [(v[z] & early).sum(0) for v in (hit, ack)], dtype=np.int32)


def unique(options):
    # Distinct decision patterns. Keep the parent and the first representative.
    x = np.vstack(options)
    active = (x != x[:, :1]).any(1)
    if not active.any():
        return np.array([0])
    rows = np.ascontiguousarray(x[active].T)
    ids = np.unique(rows.view(np.dtype((np.void, rows.strides[0]))), return_index=True)[1]
    return np.sort(ids)


def shortlist(groups, tables, j, width):
    ids = unique([t[j] for t in tables.values()])
    held, dev, cost = np.zeros((3, len(ids)))
    for key, d in groups.items():
        a,b = [t[:, ids if i==j else [0]] for i,t in enumerate(tables[key])]
        c = metrics(d, np.minimum(a,b), a<b)
        delta = c-c[:, :1]
        value = delta.T @ np.array([1., -1.6, -1.25, -.6, .15, -.15])
        loss = np.maximum(-delta.T*np.array([1., -1.5, -1., -.5, .15, -.15]), 0.).sum(1)
        if key.startswith("held:"):
            held += value
        else:
            dev += value
        cost += loss
    ranks = [held, dev, held + dev, held + dev - 3*cost, held + dev - 15*cost]
    return np.unique(np.r_[0, np.concatenate([ids[np.argsort(-rank,kind="stable")[:width]] for rank in ranks])])


def pair_counts(d, a, b):
    # Express first-stop counts as matrix products. For a 500 ms stop to
    # win, that stop must exist and precede the first 800 ms stop, or vice versa.
    n = len(d.y)
    out = np.zeros((6, a.shape[1], b.shape[1]), np.int32)
    good = d.aligned & d.y
    labels = (good, ~d.y, d.y & ~good, d.early_wrong)
    for j, (left, right) in enumerate(((a,b), (b,a))):
        ix = np.unique(left)
        ix = ix[ix < n]
        if not len(ix):
            continue
        groups = d.group[ix]
        choose = left[groups] == ix[:, None]
        later = right[groups] > ix[:, None]
        for k, label in enumerate(labels):
            use = label[ix]
            score = (choose[use].T.astype("f") @ later[use].astype("f")).astype(np.int32)
            out[k] += score.T if j else score
            if j == 0 and k < 2:
                out[4+k] = score
    return out


def evaluate(groups, tables, selections):
    shape = tuple(map(len,selections))
    ok = np.ones(shape, bool)
    merit = np.zeros(shape)
    history = {}
    for name,d in groups.items():
        a,b = [v[:,idx] for v,idx in zip(tables[name],selections,strict=True)]
        result = pair_counts(d, a, b)
        ref = result[:,0,0]
        delta = result - ref[:,None,None]
        h,f,m,p,e,q = delta
        ok &= (h>=0) & (f<=0) & (m<=0) & (p<=0)
        if not name.startswith("held:"):
            ok &= (e>=0) & (q<=0)
        gain = h-1.6*f-1.25*m-.45*p+.15*e-.15*q
        merit += gain * (1. if name.startswith("held:") else .65)
        history[name] = result
    a,b = np.unravel_index(np.where(ok,merit,-np.inf).argmax(), shape)
    counts = {k:dict(before=v[:,0,0].tolist(),after=v[:,a,b].tolist()) for k,v in history.items()}
    return (a,b), dict(counts=counts, score=float(merit[a,b]), eligible=int(ok.sum()), shape=shape)


def inputs():
    train, valid, _ = I.data("live", M.echo())
    groups = {**{"held:"+k:I.subset(d,d.holdout,True) for k,d in train.items()}, **valid}
    groups = {k:replace(v,x=v.x[:,:I.T.LENGTH].copy()) for k,v in groups.items()}
    with np.load(M.OUTPUT) as f:
        w = f["w"]
    baseline = json.loads(M.OUTPUT.with_suffix(".json").read_text())
    if sha(M.OUTPUT) != baseline["weights"]:
        raise ValueError("wrong parent")
    for k,d in groups.items():
        np.testing.assert_array_equal(M.counts(d,w), baseline["counts"][k]["after"])
    return train, groups, w


def run():
    train, groups, w = inputs()
    banks = [bank(train,w,j) for j in (0,1)]
    print("banks", [b[0].shape for b in banks],flush=True)
    tables = {k:[first(d,v,j) for j,(v,_) in enumerate(banks)] for k,d in groups.items()}
    selected = [shortlist(groups,tables,j,160) for j in (0,1)]
    print("shortlist",list(map(len,selected)),flush=True)
    best, report = evaluate(groups,tables,selected)
    picks = [s[i] for s,i in zip(selected,best)]
    result = np.column_stack([v[:,i] for i,(v,_) in zip(picks,banks)])
    report.update(code=sha(__file__),parent=sha(M.OUTPUT),plan=sha(I.PLAN),echo=sha(M.ECHO),
                  settings=[s[i] for i,(_,s) in zip(picks,banks)])
    for k,d in groups.items():
        np.testing.assert_array_equal(M.counts(d,result), report["counts"][k]["after"])
    print(report,flush=True)
    if report["score"] > 0:
        with OUT.open("xb") as f:
            np.savez_compressed(f,w=result)
        report["weights"] = sha(OUT)
        with OUT.with_suffix(".json").open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
