"""Fit residuals in the existing 500 and 800 ms intent weights, with no new graph operations."""
import json
from itertools import product
import numpy as np

from . import wide_intent as I, wide_echo_residual as E
from .integrity import sha

OUTPUT = I.OUT / "margin-live.npz"
ECHO = E.V.OUTPUT / "residual.json"


def echo():
    recipe = json.loads(ECHO.read_text())
    if (recipe["code"] != sha(E.__file__) or recipe["parent"] != sha(E.S.PATH)
            or recipe["base"] != sha(E.V.__file__) or recipe["plan"] != sha(I.PLAN)):
        raise ValueError("echo recipe has changed")
    return E.build(E.V.batch(), recipe["choices"][0])


def bank(train, ms, parent):
    columns, recipes = [parent[:, None]], [dict(parent=True)]
    solutions, specs = [], []
    for penalty in (.15, 1.):
        x, y, mass = I.calibrate(train, ms, penalty)
        logit = x @ parent[:-1] + parent[-1]
        sign = 2 * y.astype("d") - 1
        for blocks in ((), (4,), (0,), (1,4), (3,5)):
            ids = list(range(I.N))
            for j in blocks:
                start = I.N + j * I.T.WIDTH
                ids.extend(range(start, start + I.T.WIDTH))
            a = x[:, ids].astype("d")
            for cost in (.75, 2.5):
                # Emphasise the uncertain region without discarding hard errors.
                w = mass * np.where(y, 1., cost) / (1. + .12 * np.abs(logit))
                w /= w.sum()
                mu = w @ a
                inv = 1./np.maximum(.025, np.sqrt(w @ (a-mu)**2))
                z = (a-mu) * inv
                cov = (z.T*w) @ z
                margins = (.35, 1.5)
                targets = sign[:, None] * np.clip(np.array(margins) - (sign*logit)[:, None], 0., 3.)
                rhs = z.T @ (w[:,None]*targets)
                for reg in (.03, .3, 3.):
                    beta = np.linalg.solve(cov + reg * np.eye(len(ids)), rhs) * inv[:,None]
                    for j, margin in enumerate(margins):
                        delta = np.zeros(len(parent), "d")
                        delta[ids] = beta[:,j]
                        delta[-1] = w @ targets[:,j] - mu @ beta[:,j]
                        solutions.append(delta)
                        specs.append(dict(blocks=blocks, penalty=penalty, cost=cost, ridge=reg, margin=margin))
    for amount, offset in product((.2,.5,1.,1.6), (-.22,-.1,0.,.1,.22)):
        weight = parent[:,None] + amount*np.column_stack(solutions)
        weight[-1] += offset
        columns.append(weight)
        recipes.extend(dict(**s,amount=amount,offset=offset) for s in specs)
    return np.column_stack(columns).astype("f"), recipes


def counts(group, coeff):
    a, b = [I.firsts(group, coeff[:,j:j+1], ms) for j,ms in enumerate((500,800))]
    return I.paired(group,a,b)[:,0,0].astype(int)


def solve(width=48):
    correction = echo()
    train, before, parent = I.data("live")
    _, valid, _ = I.data("live", correction)
    banks = [bank(train, ms, parent[:,j]) for j,ms in enumerate((500,800))]
    groups, selected, _ = I.frontier(train, valid, [b[0] for b in banks], True, width)
    w = [bank_[0][:,ix] for bank_,ix in zip(banks, selected)]
    shape = tuple(a.shape[1] for a in w)
    eligible = np.ones(shape, bool)
    merit = np.zeros(shape)
    summary = {}
    for k,d in groups.items():
        ref = counts(before.get(k,d), parent)
        rows = I.paired(d,I.firsts(d,w[0],500),I.firsts(d,w[1],800))
        hit, false, wrong, pre, early, quick_false = delta = rows - ref[:,None,None]
        eligible &= (hit >= 0) & (false <= 0) & (wrong <= 0) & (pre <= 0)
        if k in valid:
            eligible &= (early >= 0) & (quick_false <= 0)
        score = hit - 1.4*false - wrong - .3*pre + .2*early - .1*quick_false
        merit += score * (1. if k.startswith("held:") else .5)
        summary[k] = (ref, rows)
    if not eligible.any():
        raise ValueError("no eligible combinations")
    a,b = np.unravel_index(np.where(eligible,merit,-np.inf).argmax(),shape)
    best = np.column_stack([w[0][:,a], w[1][:,b]])
    if np.any(best[I.T.LENGTH:-1]) or not np.isfinite(best).all():
        raise ValueError("unexpected extra inference terms")
    report = dict(code=sha(__file__), base=sha(I.__file__), echo=sha(ECHO), plan=sha(I.PLAN),
                  parent=sha(I.O.OUT/"live.npz"), eligible=int(eligible.sum()), score=float(merit[a,b]),
                  settings=[banks[j][1][selected[j][ix]] for j,ix in enumerate((a,b))],
                  counts={k:dict(before=v.tolist(),after=y[:,a,b].tolist()) for k,(v,y) in summary.items()})
    for k,v in report["counts"].items():
        if not np.array_equal(counts(groups[k],best),v["after"]):
            raise ValueError("single projection differs from bank")
    return best,report


if __name__ == "__main__":
    weights, result = solve()
    print(result,flush=True)
    if result["score"] > 0:
        with OUTPUT.open("xb") as f:
            np.savez_compressed(f,w=np.vstack((weights[:I.T.LENGTH],weights[-1])))
        result["weights"] = sha(OUTPUT)
        with OUTPUT.with_suffix(".json").open("x") as f:
            json.dump(result,f,indent=2)
