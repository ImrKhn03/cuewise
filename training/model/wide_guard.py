"""Add recording-domain language columns, preserving the original readout exactly."""
from itertools import product
import json

import numpy as np

from . import style_build as S, wide_style as A
from .integrity import sha

L = S.L
PATH = L.OUT / "guarded.npz"


def combine(parent, style, gate, scale, strength, cut):
    n = parent["A"].shape[1]
    order = style["order"]
    if (not np.array_equal(order[:, :3], parent["order"])
            or not np.array_equal(np.unique(order[order >= n]), np.arange(n, style["A"].shape[1]))
            or float(parent["prior"]) or float(style["prior"])):
        raise ValueError("incompatible languages")
    extra = style["A"][:, n:] * scale + strength * gate[0][:, 3, None]
    biases = style["b"][n:] * scale + strength * (gate[1][3] - cut)
    return dict(A=np.column_stack((parent["A"], extra)).astype("f"),
                b=np.concatenate((parent["b"], biases)).astype("f"), order=order,
                prior=parent["prior"])


def run():
    batch = L.W.assemble(True, True, ("natural", "short"))
    record = json.loads(S.WEIGHTS.with_suffix(".json").read_text())
    if record["inputs"] != batch.inputs or record["codes"] != list(L.CODES):
        raise ValueError("mismatched language activations")
    d = batch.data.select(batch.data.valid)
    style = S.readout()
    gate = A.style(batch)
    # Rank against the pre-refit baseline. Veto regressions against the
    # previously shipped matrix too. It has seen some older development rows.
    base = A.B.anchor(batch)
    previous = S.shipped()
    deployed = L.logits(d, previous)
    old = L.logits(d, base)
    ref = old.argmax(1)
    n = base["A"].shape[1]
    score = d.x @ style["A"][:, n:] + style["b"][n:]
    index = np.flatnonzero(style["order"][:, 3] >= n)
    extra = score[:, style["order"][index, 3] - n]
    pred = index[extra.argmax(1)]
    top, maximum = extra.max(1), old.max(1)
    channel = d.x @ gate[0][:, 3] + gate[1][3]
    common = np.isin(d.kind, ["common", "aug"])
    checks = L.fair_mask(d)
    counts = checks @ (ref == d.y).astype("f")
    candidates = []
    for scale, strength, cut in product((.6, .8, 1., 1.2, 1.4), (0., 4., 8., 12., 16., 24., 32.), (.35,.5,.65,.8)):
        proposed = scale * top + strength * (channel - cut)
        active = proposed > maximum
        if np.any((proposed > deployed.max(1) - .01) & ~common & (deployed.argmax(1) == d.y) & (pred != d.y)):
            continue
        updated = np.where(active, pred, ref)
        if np.any((updated != ref) & ~common & (ref == d.y)):
            continue
        result = checks @ (updated == d.y).astype("f")
        if np.any(result < counts):
            continue
        improvement = int(((updated == d.y) & common).sum() - ((ref == d.y) & common).sum())
        candidates.append((improvement, -strength, scale, cut))
    if not candidates:
        raise ValueError("no protected projection")
    gain, negative, scale, cut = max(candidates)
    setting = dict(scale=scale, strength=-negative, cut=cut)
    final = combine(previous, style, gate, **setting)
    result = dict(settings=setting, development_gain=gain, eligible=len(candidates),
                  code=sha(__file__), style=sha(S.WEIGHTS), parent=sha(L.F.WEIGHTS),
                  recipe=sha(A.__file__), plan=sha(A.W.PLAN))
    for name, weights in (("anchor", base), ("shipped", previous)):
        before = L.logits(d, weights)
        after = L.logits(d, combine(weights, style, gate, **setting))
        a, b = before.argmax(1), after.argmax(1)
        lost = (a == d.y) & (b != d.y)
        if np.any(lost & ~common):
            raise ValueError("protected row lost on " + name)
        result[name] = dict(before=L.evaluate(d,before), after=L.evaluate(d,after),
                            protected_losses=int((lost & ~common).sum()),
                            changes=int((a != b).sum()), losses=int(lost.sum()))
        for k,v in result[name]["before"].items():
            if result[name]["after"][k][0] < v[0]:
                raise ValueError("cohort regression: "+k)
        print(name,setting, {k:[v[0],result[name]["after"][k][0],v[1]]
                            for k,v in result[name]["before"].items() if v!=result[name]["after"][k]}, flush=True)
    with PATH.open("xb") as f:
        np.savez_compressed(f, **final)
    result["weights"] = sha(PATH)
    with PATH.with_suffix(".json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__ == "__main__":
    run()
