"""Estimate the consequences of advancing a decision to a later pause read.

Only used in the delay experiment. All fitted labels come from training
conversations. Each score uses the current audio and elapsed silence.
"""
from dataclasses import dataclass
import json
import numpy as np

from . import turn_pool as P, turn_prosody as A
from .integrity import sha
from .repeated import Replay, describe, logit, paired, timers

OUT = A.POOL.parent / "remaining"
CLOCK = np.array([*P.READS, 1500])
THRESHOLD = .81
SLOPE = 3.
LAMBDA = 1000.  # pool_and_heads penalty from the training folds in step 2


@dataclass
class Windows:
    replay: Replay
    ids: np.ndarray
    reads: np.ndarray
    x: np.ndarray
    targets: np.ndarray


def labels(end, seconds, index):
    """A continuation exactly on the next deadline also avoids a cut-in."""
    return np.column_stack((end, (~end) & (seconds <= CLOCK[index+1]/1000.))).astype(float)


def prepare(name, rows):
    A.checked(name, rows)
    stored = P.load_split(A.POOL, name)
    meta = stored["meta"]
    ids = meta[:, 0].astype(int)
    j = np.searchsorted(P.READS, meta[:, 1])
    prob = np.full((len(rows), 4, 2), np.nan)
    prob[ids, j] = meta[:, 2:]
    replay = Replay(np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in rows]),
                    np.array([r["end_of_turn"] for r in rows]), prob,
                    np.array([name + "/" + r["session"] for r in rows]))
    expected = replay.pause[:, None] > (CLOCK[:4] / 1000.)
    if not np.array_equal(np.isfinite(prob).all(2), expected) or len(meta) != expected.sum():
        raise ValueError("misaligned windows")
    if name.startswith("val-"):
        actual = A.parent.saved(A.POOL.parent / "reads", name[4:], rows, A.ROOT, P.PARENT)
        np.testing.assert_array_equal(prob, actual[:, :, :2])
    later = j > 0
    ids, j = ids[later], j[later]
    # Same hidden states as step 2 plus the two scores and the read time.
    x = np.column_stack((stored["x"][later][:, P.columns("pool_and_heads")],
                         logit(meta[later, 2:]), j == 2, j == 3)).astype(np.float64)
    return Windows(replay, ids, j, x, labels(replay.end[ids], replay.pause[ids], j))


def solve(x, y):
    (z,), (mean, scale) = P.standardize(x)
    z = np.column_stack((z, np.ones(len(z))))
    # Unshrunk log odds, two time offsets and intercept.
    penalty = np.full(z.shape[1], LAMBDA * len(z)/1000)
    penalty[-5:] = 0
    w = np.linalg.solve(z.T @ z + np.diag(penalty), z.T @ y)
    return np.vstack((w[:-1]/scale[:,None], w[-1] - (mean/scale) @ w[:-1]))


def project(w, x):
    return np.clip(x @ w[:-1] + w[-1], 0., 1.)


def scores(data):
    train = [data["train-"+n] for n in P.TRAIN]
    x = np.vstack([v.x for v in train])
    y = np.vstack([v.targets for v in train])
    fold = P.folds(np.concatenate([v.replay.session[v.ids] for v in train]))
    held = np.full_like(y, np.nan)
    for k in np.unique(fold):
        kept = fold != k
        held[~kept] = project(solve(x[kept], y[kept]), x[~kept])
    w = solve(x, y)
    splits = np.cumsum([len(t.ids) for t in train])[:-1]
    predictions = dict(zip(P.TRAIN, np.split(held, splits), strict=True))
    result = {}
    for n, part in data.items():
        result[n] = np.full((*part.replay.scores.shape[:2], 2), np.nan)
        if n.startswith("train-"):
            a = predictions[n.removeprefix("train-")]
        else:
            a = project(w, part.x)
        if not np.isfinite(a).all():
            raise ValueError("non-finite learned scores")
        result[n][part.ids, part.reads] = a
    return w, result


def deadlines(probabilities, estimates, rules):
    """Start with the exact parent clock. A deadline at a read has already fired.

    Benefit is proportional to the time saved by acting now. Risk is the
    chance that waiting one more read would have prevented a cut-in.
    """
    cost, release, delay = np.array(rules).T
    at = np.full((len(probabilities), len(cost)), 1500.)
    for j, now in enumerate(P.READS):
        eot, hold = probabilities[:, j].T
        due = np.ceil(1000*(logit(THRESHOLD)-logit(eot))/SLOPE)
        due = np.where(hold >= .5, 1500., np.clip(due, now, 1500.))[:,None]
        if j:
            finish, risk = estimates[:, j].T
            value = finish[:,None] * (CLOCK[j+1]-now)/1000 - risk[:,None] * cost
            # The next read always replaces a pending deadline. Keep the
            # original safety ceiling as a fallback if no read is made.
            due = np.where(value >= release, now, np.where(value <= -delay, 1500., due))
        at = np.where(np.isfinite(eot[:,None]) & (at > now), np.minimum(due, 1500.), at)
    return at


def measurement(data, at):
    result = describe(data, at)
    result["ceiling"] = int((data.end & (at == 1500) & (data.pause > 1.5)).sum())
    return result


def respects(base, candidate):
    return all(candidate[k] <= base[k] for k in ("cuts","mean_ms","p90_ms","missed","ceiling")) and (
        candidate["by_500"] >= base["by_500"])


def run():
    parts = {n:prepare(n,rows) for n,rows in A.splits().items()}
    w, estimates = scores(parts)
    rules = [(cost, early, late) for cost in (1.,2.,4.,8.)
             for early in (.05,.10,.15,.20,.25) for late in (.25,.5,1.,2.,100.)]
    tables = {}
    for n, part in parts.items():
        d = part.replay
        before = timers(d.scores[:,:,0], d.scores[:,:,1], np.array([THRESHOLD]), SLOPE)[:,0]
        after = deadlines(d.scores, estimates[n], rules)
        tables[n] = (before, after, measurement(d,before), [measurement(d,a) for a in after.T])

    def rank(keys):
        eligible = [i for i in range(len(rules)) if all(respects(tables[k][2],tables[k][3][i]) for k in keys)]
        def total(i):
            return sum(tables[k][3][i]["mean_ms"] * tables[k][2]["ends"] for k in keys)
        return sorted(eligible,key=total)

    train = ["train-"+n for n in P.TRAIN]
    val = ["val-"+n for n in P.FIT]
    fit = rank(train)
    ok = rank(val)
    joint = [i for i in fit if i in ok]
    report = dict(code=sha(__file__), parent=sha(P.PARENT), trials=len(rules),
                  train_pass=len(fit), dev_pass=len(ok), joint_pass=len(joint))
    print(report, flush=True)
    for tag, choices in (("training_choice", fit), ("development_screen", ok), ("both", joint)):
        if not choices:
            continue
        i = choices[0]
        result = report[tag] = dict(rule=rules[i], sets={})
        print(tag, rules[i])
        for k in val+train:
            before, after, b, rows = tables[k]
            d = parts[k].replay
            result["sets"][k] = dict(parent=b, edited=rows[i], intervals=paired(d,after[:,i],before))
            print(k, rows[i])
    OUT.mkdir(exist_ok=True)
    with (OUT/"weights.npz").open("xb") as f:
        np.savez(f, w=w, **estimates)
    report["weights"] = sha(OUT/"weights.npz")
    report["rules"] = rules
    report["tables"] = {k:dict(parent=b, candidates=rows) for k,(_,_,b,rows) in tables.items()}
    (OUT/"screen.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
