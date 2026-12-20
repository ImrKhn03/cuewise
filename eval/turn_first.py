"""Calibrate only deadlines already scheduled by the first read before 500 ms.

Both schedules preserve the later reads and the full policy for long pauses.
The VAD check also tests an earlier second read at 480 ms separately.
"""
from itertools import product
import json
import numpy as np

from model import turn_finish as F
from model.integrity import sha
from model.repeated import logit, paired

# Scale of the fold-specific correction, stretch around a pivot in milliseconds.
RULES = list(product((0., .25, .5, 1.), (1., 1.5, 2., 3.), (300, 350, 400, 450)))
RULES = [r for r in RULES if r[1] != 1 or r[2] == 300]
BASE = RULES[0]


def adjust(ms, delta, rules, limit=500):
    factor, stretch, pivot = np.array(rules).T
    updated = np.ceil(pivot + (ms-pivot)*stretch - delta*factor*1000/F.T.SLOPE)
    # Do not allow a new decision at a pause that used to require a second
    # inference. Never make an immediate decision slower.
    return np.where((ms > 200) & (ms <= limit), np.clip(updated, 200, limit), ms)


def deadlines(d, delta, rules=RULES):
    old = F.deadlines(d.scores, delta, [F.BASE])
    ms = np.ceil(1000*(logit(F.T.THRESHOLD)-logit(d.scores[:,0,None]))/F.T.SLOPE)
    new = adjust(ms, delta[:,0,None], rules)
    return np.where(ms <= 500, np.maximum(200, new), old)


def main():
    data = {n:F.extract(n, rows) for n,rows in F.A.splits().items()}
    w, residual = F.fit(data)
    with np.load(F.OUT / "correction.npz", allow_pickle=False) as file:
        np.testing.assert_allclose(file["w"], w, rtol=1e-9, atol=1e-9)
    train = [n for n in data if n.startswith("train-")]
    val = [n for n in data if n.startswith("val-")]
    times, tables = {}, {}
    for n,(d,_,_,_) in data.items():
        times[n] = deadlines(d, residual[n])
        tables[n] = [F.T.measurement(d, t) for t in times[n].T]
    def eligible(names, weight):
        ids = [i for i,rule in enumerate(RULES) if bool(rule[0]) == weight and i and
               all(F.T.respects(tables[n][0], tables[n][i]) for n in names)]
        return sorted(ids, key=lambda i:sum(tables[n][i]["mean_ms"]*tables[n][i]["ends"] for n in names))
    report = dict(weights=sha(F.OUT / "correction.npz"), code=sha(__file__), fit=sha(F.__file__),
                  grid=RULES, tables=tables, choices={}, results={})
    choices = report["choices"]
    choices["current"] = BASE
    for weight, title in [(False,"clock"), (True,"bounded")]:
        a, b = eligible(train, weight), eligible(val, weight)
        print(title, len(a), "training", len(b), "development", len(set(a)&set(b)), "both")
        if a:
            choices[title] = RULES[a[0]]
        if b and (not a or a[0] != b[0]):
            choices[title+"_dev_screen"] = RULES[b[0]]
    for label,rule in choices.items():
        i = RULES.index(rule)
        print(label,rule)
        result = report["results"][label] = {}
        for n in val:
            d, ts = data[n][0], times[n]
            result[n] = dict(**tables[n][i], intervals=paired(d,ts[:,i],ts[:,0]))
            print(n, tables[n][i])
    with (F.OUT/"early.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
