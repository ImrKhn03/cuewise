"""Closed-form correction to Full's finish log odds with continuation disabled.

Train on frozen attention and finish states. One ridge solve estimates a
log-odds correction around the incumbent. Select on out-of-fold training
decisions, then report development outcomes separately. The source graph
and the live settings are read-only.
"""
from itertools import product
import json
import numpy as np

from . import turn_pool as P, turn_prosody as A, turn_remaining as T
from .integrity import sha
from .repeated import logit, Replay, paired

OUT = A.POOL.parent / "finish"
BASE = (0., 0., 3.)  # correction scale, log-odds offset, silence slope
GRID = list(product((0., .25, .5, 1., 1.5), (-.3, -.2, -.1, 0., .1, .2, .3),
                    (2.5, 2.75, 3., 3.25, 3.5, 3.75, 4.)))


def solve(x, p, y):
    """Damped Newton step. Fold centering into the intercept for export."""
    (z,), (mean, scale) = P.standardize(x)
    z = np.column_stack((z, np.ones(len(z))))
    curvature = p * (1.-p)
    penalty = np.full(z.shape[1], .1 * len(z))
    penalty[-1] = 0
    normal = (z.T * curvature) @ z + np.diag(penalty)
    w = np.linalg.solve(normal, z.T @ (y-p))
    return np.r_[w[:-1] / scale, w[-1] - (mean / scale) @ w[:-1]]


def extract(name, rows):
    A.checked(name, rows)
    stored = P.load_split(A.POOL, name)
    meta = stored["meta"]
    ids = meta[:,0].astype(int)
    j = np.searchsorted(P.READS, meta[:,1])
    pause = np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in rows])
    end = np.array([r["end_of_turn"] for r in rows])
    groups = np.array([name+"/"+r["session"] for r in rows])
    p = np.full((len(rows), len(P.READS)), np.nan)
    p[ids,j] = meta[:,2]
    if not np.array_equal(np.isfinite(p), pause[:,None]*1000 > P.READS) or len(meta) != np.isfinite(p).sum():
        raise ValueError("wrong windows")
    if name.startswith("val-"):
        ref = A.parent.saved(OUT.parent/"reads", name[4:], rows, A.ROOT, P.PARENT)
        np.testing.assert_array_equal(p, ref[:,:,0])
    # Restrict features to the attention vector and finish head. The last
    # 64 states in pool_and_heads belong to the unused continuation head.
    cols = P.columns("pool_and_heads")[:P.WIDTH+P.HIDDEN]
    return Replay(pause, end, p, groups), ids, j, stored["x"][:,cols].astype(float)


def fit(data):
    train = [v for n,v in data.items() if n.startswith("train-")]
    x = np.vstack([a for _,_,_,a in train])
    y = np.concatenate([d.end[i] for d,i,_,_ in train])
    p = np.concatenate([d.scores[i,j] for d,i,j,_ in train])
    fold = P.folds(np.concatenate([d.session[i] for d,i,_,_ in train]))
    held = np.full(len(y), np.nan)
    for k in np.unique(fold):
        use = fold != k
        held[~use] = P.score(x[~use], solve(x[use], p[use], y[use]))
    if not np.isfinite(held).all():
        raise ValueError("missing fold predictions")
    w = solve(x,p,y)
    out, offset = {}, 0
    for n,(d,i,j,a) in data.items():
        correction = np.zeros_like(d.scores)
        if n.startswith("train-"):
            correction[i,j] = held[offset:offset+len(i)]
            offset += len(i)
        else:
            correction[i,j] = P.score(a,w)
        out[n] = correction
    return w, out


def deadlines(p, residual, rules=GRID):
    factor, offset, slope = np.array(rules).T
    due = np.full((len(p), len(rules)), 1500.)
    for j,now in enumerate(P.READS):
        step = logit(p[:,j,None]) + residual[:,j,None]*factor + offset
        ms = np.ceil(1000 * (logit(T.THRESHOLD) - np.clip(step, logit(1e-6), logit(1-1e-6))) / slope)
        due = np.where(np.isfinite(step) & (due > now), np.clip(ms, now, 1500), due)
    return due


def rank(tables, names, weights):
    eligible = [i for i,r in enumerate(GRID) if bool(r[0]) == weights and r != BASE and
                all(T.respects(tables[n][GRID.index(BASE)], tables[n][i]) for n in names)]
    return sorted(eligible, key=lambda i: sum(tables[n][i]["mean_ms"] * tables[n][i]["ends"] for n in names))


def main():
    data = {n:extract(n,rows) for n,rows in A.splits().items()}
    w, residual = fit(data)
    train = [n for n in data if n.startswith("train-")]
    val = [n for n in data if n.startswith("val-")]
    times, tables = {}, {}
    for n,(d,_,_,_) in data.items():
        times[n] = deadlines(d.scores, residual[n])
        tables[n] = [T.measurement(d, t) for t in times[n].T]
    report = dict(code=sha(__file__), source=sha(P.PARENT), trials=len(GRID), rules={}, results={})
    picks = report["rules"]
    picks["current"] = BASE
    for weighted, label in [(False,"settings"), (True,"weights")]:
        fit_ok = rank(tables, train, weighted)
        dev_ok = rank(tables, val, weighted)
        print(label, "eligible on training", len(fit_ok), "development", len(dev_ok))
        # Even a failed edit gets measured. Keep the uncalibrated solve
        # or a +0.1 logit change as a fixed diagnostic in that case.
        trial = GRID[fit_ok[0]] if fit_ok else ((1.,0.,3.) if weighted else (0.,.1,3.))
        picks[label if fit_ok else label+"_diagnostic"] = trial
        if dev_ok and GRID[dev_ok[0]] != trial:
            picks[label+"_dev_screen"] = GRID[dev_ok[0]]
    for key, rule in picks.items():
        index = GRID.index(rule)
        stats = report["results"][key] = {}
        print(key,rule)
        for n in val:
            d = data[n][0]
            stats[n] = dict(**tables[n][index], paired=paired(d,times[n][:,index],times[n][:,GRID.index(BASE)]))
            print(n, tables[n][index])
    OUT.mkdir(exist_ok=True)
    with (OUT/"correction.npz").open("xb") as f:
        np.savez(f, w=w)
    report["weights"] = sha(OUT/"correction.npz")
    report["tables"] = tables
    report["grid"] = GRID
    (OUT/"screen.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
