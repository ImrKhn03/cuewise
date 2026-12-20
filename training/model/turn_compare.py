"""Score a proposed addition to the first read on the fixed step 2 split."""
from pathlib import Path
import json
import numpy as np
from . import turn_prosody as acoustic, turn_pool as pool
from .integrity import sha


def fit(x, y, sessions, valid):
    lam, curve = pool.choose_lambda(x, y, sessions, free=1)
    (train,), (mu, scale) = pool.standardize(x)
    w = pool.ridge(train, y, lam, free=1)
    # Fold centering and scaling into the weights to use a single affine map.
    weights = w[:-1] / scale
    offset = w[-1] - mu @ weights
    outputs = {n:values @ weights + offset for n, values in valid.items()}
    return outputs, dict(penalty=lam, train_cv=curve), np.r_[weights, offset]


def results(predictions, labels, reference):
    report = {}
    for n in [*labels, "pooled"]:
        def get(d):
            return np.concatenate(list(d.values())) if n == "pooled" else d[n]
        y = get(labels)
        parent = pool.auroc(get(reference), y)
        new = pool.auroc(get(predictions), y)
        report[n] = dict(n=len(y), parent=parent, readout=new, gain=new-parent)
    passed = report["pooled"]["gain"] >= .02 and all(v["gain"] >= 0 for v in report.values())
    return dict(auroc=report, passed=bool(passed))


def compare(out: Path, addition, identity):
    out.mkdir(exist_ok=True, parents=True)
    split = acoustic.splits()
    labels, sessions, baseline, extra, raw = {}, {}, {}, {}, {}
    for name, rows in split.items():
        x, meta, info = acoustic.checked(name, rows)
        baseline[name] = x
        raw[name] = pool.logit(meta[:, 2])
        extra[name] = addition(name, rows, info)
        if len(extra[name]) != len(x) or not np.isfinite(extra[name]).all():
            raise ValueError("unexpected projection inputs")
        labels[name] = np.asarray([r["end_of_turn"] for r in rows])
        sessions[name] = [name + "/" + r["session"] for r in rows]
    def train(d):
        return np.concatenate([d["train-"+n] for n in pool.TRAIN])
    def val(d):
        return {n:d["val-"+n] for n in pool.FIT}
    y, groups = train(labels).astype(float), train(sessions)
    info = dict(training_rows=len(y), training_sessions=len(np.unique(groups)), identity=identity,
                code=sha(__file__), parent=sha(pool.PARENT), pool_code=sha(pool.__file__))
    before, cv, _ = fit(train(baseline), y, groups, val(baseline))
    info["step2"] = dict(**cv, **results(before, val(labels), val(raw)))
    x = {n:np.hstack((extra[n], baseline[n])) for n in split}
    after, cv, weights = fit(train(x), y, groups, val(x))
    info["against_step2"] = dict(**cv, **results(after, val(labels), before))
    info["against_parent"] = results(after, val(labels), val(raw))
    info["passed"] = info["against_step2"]["passed"] and info["against_parent"]["passed"]
    path = out / "projection.npz"
    with path.open("xb") as f:
        np.savez(f, weights=weights, **after)
    info["projection"] = sha(path)
    (out / "result.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print("training", len(y), "sessions", len(np.unique(groups)), "penalty", cv["penalty"])
    for n in (*pool.FIT, "pooled"):
        print(n, *(round(m["auroc"][n][field], 5) for m,field in (
            (info["step2"],"parent"), (info["step2"],"readout"),
            (info["against_step2"],"readout"), (info["against_step2"],"gain"))))
    print("passed", info["passed"])


if __name__ == "__main__":
    compare(acoustic.OUT, acoustic.features, {"prosody":sha(acoustic.__file__)})
