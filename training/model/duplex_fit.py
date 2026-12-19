"""Fit two residual logits on training data, using only existing validation for selection."""
import json

import numpy as np
import torch
from .duplex_features import WORK, SOURCE, FLOOR, read, datasets
from .integrity import sha


def stack(*groups):
    return {k: np.concatenate([g[k] for g in groups]) for k in groups[0]}


def design(d):
    return np.column_stack([d["room"], d["floor"], d["raw"], d["logits"],
                            d["match"].max(1), d["tail"].max(1)]).astype(float)


def base(d, echo):
    z = d["logits"].astype(float)
    return d["raw"][:, 0] if echo else z[:, 1] - np.logaddexp(z[:, 0], z[:, 2])


def fit(data, echo, ridge):
    """BCE on the old log odds plus a linear correction. Fold feature scaling into the parameters."""
    x, y, offset = [torch.as_tensor(v, dtype=torch.float64) for v in
                    (design(data), data["truth"][:, 0], base(data, echo))]
    center, scale = x.mean(0), x.std(0).clamp_min(.03)
    x = (x - center) / scale
    w = torch.zeros(x.shape[1], dtype=x.dtype, requires_grad=True)
    b = torch.zeros((), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=120, line_search_fn="strong_wolfe")
    def objective():
        opt.zero_grad()
        z = offset + x @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + ridge * w.square().sum()
        loss.backward()
        return loss
    opt.step(objective)
    weights = w.detach() / scale
    return weights.numpy(), float(b.detach() - center @ weights)


def flags(d, weights):
    w, b = weights
    return (base(d, True) + design(d) @ w + b >= 0) | (d["direct"][:, 0] > .5)


def echo_report(d, y):
    true, talk = d["truth"][:, 0].astype(bool), d["talk"][:, 0]
    return dict(total=len(y), positives=int(true.sum()), caught=int(y[true].sum()),
                talk=int(talk.sum()), vetoes=int(y[talk].sum()), other_fp=int(y[~true & ~talk].sum()))


def select_echo(train, dev):
    original = echo_report(dev, dev["echo"][:, 0] >= .5)
    choices = [(0., np.zeros(design(train).shape[1]), 0.)]
    choices.extend((r, *fit(train, True, r)) for r in (.001, .01, .1))
    best = None
    for ridge, w, b in choices:
        logits = base(dev, True) + design(dev) @ w + b
        train_logits = base(train, True) + design(train) @ w + b
        for shift in np.arange(-6., .01, .1).round(2):
            seen = echo_report(train, (train_logits + shift >= 0) | (train["direct"][:, 0] > .5))
            # Protect both training and development talkers. A single favorable seed
            # can hide excessive echo vetoes even on clips used to fit the correction.
            if seen["vetoes"] > .005 * seen["talk"]:
                continue
            result = echo_report(dev, (logits + shift >= 0) | (dev["direct"][:, 0] > .5))
            if (result["vetoes"] > .0075 * result["talk"] or result["other_fp"] > original["other_fp"]
                    or result["caught"] < .80 * result["positives"]):
                continue
            score = (result["caught"], -result["other_fp"], -result["vetoes"], -ridge)
            if best is None or score > best[0]:
                best = (score, (w, b + shift), dict(ridge=ridge, shift=float(shift), training=seen, metrics=result))
    if best is None:
        raise ValueError("no echo edit qualified")
    return best[1], dict(parent=original, selected=best[2])


def floor_report(truth, action):
    return dict(caught=int(action[truth].sum()), interruptions=int(truth.sum()),
                stops=int(action[~truth].sum()), acknowledgments=int((~truth).sum()))


def select_floor(train, dev, echo):
    y = [d["truth"][:, 0].astype(bool) for d in dev]
    original = [floor_report(t, (d["barge"][:, 0] >= .5) & ((i == 0) | (d["echo"][:, 0] < .5)))
                for i, (t, d) in enumerate(zip(y, dev))]
    permitted = [np.ones(len(y[0]), bool), ~flags(dev[1], echo)]
    best = None
    width = design(train).shape[1]
    for ridge in (.001, .01, .1):
        w, b = fit(train, False, ridge)
        delta = [design(d) @ w + b for d in dev]
        for mix in (.25, .5, 1.):
            logits = [base(d, False) + mix * correction for d, correction in zip(dev, delta)]
            for shift in np.arange(-.6, .61, .05).round(2):
                reports = [floor_report(t, (z + shift >= 0) & ok) for t, z, ok in zip(y, logits, permitted)]
                if any(r["stops"] > p["stops"] + 1 or r["caught"] < p["caught"]
                       for r, p in zip(reports, original)):
                    continue
                gain = sum(r["caught"] - p["caught"] - 2 * (r["stops"] - p["stops"])
                           for r, p in zip(reports, original))
                if gain > 0 and (best is None or gain > best[0]):
                    best = (gain, (mix*w, mix*b + shift), dict(ridge=ridge, mix=mix, shift=float(shift), metrics=reports))
    if best is None:
        reports = [floor_report(t, (base(d, False) >= 0) & ok) for t, d, ok in zip(y, dev, permitted)]
        best = (0, (np.zeros(width), 0.), dict(mix=0., metrics=reports))
    return best[1], dict(parent=original, selected=best[2])


def main():
    torch.set_num_threads(1)
    data = {split: {name: read(name, split, rows) for name, rows in datasets(split).items()}
            for split in ("train", "val")}
    train, dev = data["train"], data["val"]
    echo, e = select_echo(train["echo"], dev["echo"])
    clean, mixed = [stack(*(dev[n + s] for n in FLOOR)) for s in ("", "_mixed")]
    floor, f = select_floor(stack(*(v for k, v in train.items() if k != "echo")), [clean, mixed], echo)
    w = np.column_stack([echo[0], floor[0]]).astype("f")
    b = np.array([echo[1], floor[1]], dtype="f")
    if not np.isfinite(w).all() or not np.isfinite(b).all():
        raise ValueError("invalid correction")
    path = WORK / "correction.npz"
    with path.open("xb") as out:
        np.savez(out, weights=w, bias=b)
    report = dict(parent_sha256=sha(SOURCE), weights=sha(path), code=sha(__file__),
                  counts={k: {n: len(d["truth"]) for n,d in groups.items()} for k,groups in data.items()},
                  files={p.name: sha(p) for s in data for p in WORK.glob(s+"-*.npz")}, echo=e, floor=f)
    with (WORK / "selection.json").open("x") as out:
        json.dump(report, out, indent=2)
    print(e, f)


if __name__ == "__main__":
    main()
