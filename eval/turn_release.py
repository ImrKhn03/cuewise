"""Step 5. Development selection for optional release of pending decisions.

The first score, due timestamps and all other heads remain untouched. Skip
the hold only when enough evidence supports releasing it. The cost differs
between moving a short deadline forward and skipping the entire hold.
"""
from itertools import product
import json

import numpy as np

from model import turn_remaining as T
from model.repeated import timers, logit, paired
from model.integrity import sha

# Moving a near deadline up to a read uses the current finish evidence.
# Crossing a continuation hold needs stronger evidence. The last read
# has only 300 ms left to lose, so score it independently.
NEAR = (0., .1, .2, .3, .4, .5, 2.)
HOLD = (.3, .4, .5, .6, .7, 2.)
FINAL = (.2, .3, .4, .5, .6, .7, 2.)
RULES = [r for r in product(NEAR, HOLD, FINAL) if r[1] >= r[0]]


def schedule(prob, estimates, rules):
    """Advance only. Never make any pause longer. No lookahead."""
    short, held, final = np.asarray(rules).T
    at = np.full((len(prob), len(rules)), 1500.)
    for j, now in enumerate(T.P.READS):
        eot, hold = prob[:, j].T
        due = np.ceil(1000*(logit(T.THRESHOLD)-logit(eot))/T.SLOPE)
        due = np.where(hold >= .5, 1500., np.clip(due, now, 1500.))[:,None]
        if j:
            finish, risk = estimates[:,j].T
            margin = (finish - risk)[:,None]
            threshold = final if now == 1200 else np.where(due <= T.CLOCK[j+1], short, held)
            due = np.where(margin >= threshold, now, due)
        at = np.where(np.isfinite(eot[:,None]) & (at > now), due, at)
    return at


def compare(d, score):
    base = timers(d.scores[:,:,0], d.scores[:,:,1], np.array([T.THRESHOLD]), T.SLOPE)[:,0]
    trial = schedule(d.scores, score, RULES)
    # An early release can also change the result of a later read. Compare
    # actual deadlines and cuts on each individual pause, not aggregate alone.
    fired = trial/1000 < d.pause[:,None]
    original = base/1000 < d.pause
    new_cut = fired & ~d.end[:,None] & ~original[:,None]
    if np.any(trial > base[:,None]):
        raise ValueError("wait increased")
    saved = (np.where(original, base, 1500)[:,None] - np.where(fired,trial,1500))[d.end].sum(axis=0)
    return base, trial, new_cut.sum(axis=0), saved


def main():
    root = T.OUT
    meta = json.loads((root / "screen.json").read_text())
    if (meta["code"] != sha(T.__file__) or meta["weights"] != sha(root/"weights.npz")
            or meta["parent"] != sha(T.P.PARENT)):
        raise ValueError("wrong target scores")
    sets = T.A.splits()
    with np.load(root / "weights.npz", allow_pickle=False) as cache:
        results = {}
        for name,rows in sets.items():
            data = T.prepare(name,rows).replay
            results[name] = data, *compare(data,cache[name])
    def order(prefix):
        items = [r for n,r in results.items() if n.startswith(prefix)]
        gained = sum(r[-1] for r in items)
        new = sum(r[-2] for r in items)
        return [int(i) for i in (-gained).argsort(kind="stable") if not new[i] and gained[i] > 0]
    fit, dev = order("train-"), order("val-")
    report = dict(code=sha(__file__), scores=meta["weights"], trials=len(RULES),
                  fit_pass=len(fit), validation_pass=len(dev))
    for tag, candidates in (("trained", fit), ("screened", [i for i in dev if i in fit])):
        if not candidates:
            print("no gain", tag)
            continue
        i = candidates[0]
        entry = report[tag] = dict(rule=RULES[i], sets={})
        print(tag, RULES[i])
        for n,(data, before, trial, new, saved) in results.items():
            after = trial[:,i]
            a, b = T.measurement(data,before), T.measurement(data,after)
            entry["sets"][n] = dict(parent=a, edited=b, saved_ms=int(saved[i]), extra_cuts=int(new[i]),
                paired=paired(data,after,before), by_call={
                    name:dict(advanced=int(np.sum((after < before) & (data.session == name))),
                              new_cuts=int(np.sum((data.session == name) & ~data.end &
                                      (after/1000 < data.pause) & (before/1000 >= data.pause))))
                    for name in np.unique(data.session)})
            if n.startswith("val"):
                print(n, b)
    with (root/"release.json").open("x") as f:
        json.dump(report,f,indent=2)


if __name__ == "__main__":
    main()
