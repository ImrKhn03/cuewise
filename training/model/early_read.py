"""Step 6 of the delay plan: a 300 ms interruption read beside the 500 and 800 ms reads.

The 300 ms read takes the 500 ms feature path of the live overlap branch with
the caller's last 300 ms of filtered audio, and fits a column of its own for
the existing overlap projection.

PYTHONPATH=training:python:eval .venv-train/bin/python -m model.early_read probe
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh, TensorProto

from .integrity import sha

PARENT = Path("runs/full-v098/room-filter/cuewise-full.onnx")
PARENT_SHA = "9063a1ce268f0f0667098142113dd0fc12de459869e118f2fa6a122d87ded649"
OUT = Path("runs/delay-plan/early")
PROBE = OUT / "probe.onnx"
FEATURES = "probe.features"
WIDTH = 1179
LIVE = {500: 2, 800: 3}
READS = (300, 500, 800)


def parent_columns():
    """The live 500 and 800 ms columns of the parent projection, as (weight, bias)."""
    graph = onnx.load(PARENT, load_external_data=False).graph
    select = next(n for n in graph.node if n.name == "overlap.select")
    then = next(a.g for a in select.attribute if a.name == "then_branch")
    params = {i.name: nh.to_array(i) for i in then.initializer}
    weight, bias = params["overlap.scores.weight"], params["overlap.scores.bias"]
    if weight.shape != (WIDTH, 4) or bias.shape != (4,):
        raise ValueError("unexpected overlap projection")
    return weight.astype("d"), bias.astype("d")


def probe():
    """Copy the parent and also return the overlap features. Every original output is unchanged."""
    if sha(PARENT) != PARENT_SHA:
        raise ValueError("wrong parent")
    model = onnx.load(PARENT)
    select = next(n for n in model.graph.node if n.name == "overlap.select")
    then = next(a.g for a in select.attribute if a.name == "then_branch")
    other = next(a.g for a in select.attribute if a.name == "else_branch")
    if [o.name for o in then.output] != ["overlap.probability", "overlap.ack"]:
        raise ValueError("unexpected overlap branch")
    then.output.append(helper.make_tensor_value_info("overlap.features", TensorProto.FLOAT, ["probe_rows", WIDTH]))
    other.initializer.append(nh.from_array(np.zeros((1, WIDTH), np.float32), "probe.blank"))
    other.node.append(helper.make_node("Identity", ["probe.blank"], ["probe.blank.out"]))
    other.output.append(helper.make_tensor_value_info("probe.blank.out", TensorProto.FLOAT, ["probe_rows", WIDTH]))
    select.output.append(FEATURES)
    model.graph.output.append(helper.make_tensor_value_info(FEATURES, TensorProto.FLOAT, ["probe_rows", WIDTH]))
    onnx.checker.check_model(model)
    OUT.mkdir(parents=True, exist_ok=True)
    with PROBE.open("xb") as f:
        f.write(model.SerializeToString())
    return sha(PROBE)


def first_stops(case, stop, cases):
    """First stopping row of each case for every candidate column, or -1.

    Rows are reads in emission order and `case` must not decrease. A stop ends
    the playback period, so later reads of that case never act.
    """
    stop = np.asarray(stop, bool).reshape(len(case), -1)
    if np.any(np.diff(case) < 0):
        raise ValueError("reads out of order")
    first = np.full((cases, stop.shape[1]), -1)
    if not len(case):
        return first
    starts = np.r_[0, np.flatnonzero(np.diff(case)) + 1]
    rows = np.where(stop, np.arange(len(case))[:, None], len(case))
    best = np.minimum.reduceat(rows, starts, axis=0)
    first[case[starts]] = np.where(best < len(case), best, -1)
    return first


COUNTS = ("timely", "false", "mistimed", "aligned_miss", "other_miss", "quiet", "pre")


def load(name, reads):
    path = OUT / f"{name}-{reads}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["data"] != sha(path) or meta["probe"] != sha(PROBE) or meta["parent"] != PARENT_SHA:
        raise ValueError("stale capture " + path.name)
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    d["timed"] = np.any(d["features"] != 0, axis=1)
    d["allowed"] = d["silent"] | np.isnan(d["echo"]) | (d["echo"] < meta["echo_threshold"])
    d["threshold"] = meta["barge_threshold"]
    return d


def parent_stop(d):
    """The latest file's decisions: the 500 and 800 ms reads only."""
    return d["allowed"] & (d["barge"] >= d["threshold"]) & (d["ms"] != 300)


def early_barge(d, weight, bias):
    """barge_in at every 300 ms read for candidate columns. Reads without the timed branch keep the graph's value."""
    early = d["ms"] == 300
    z = d["features"][early].astype("d") @ np.asarray(weight, "d").reshape(WIDTH, -1) + np.asarray(bias, "d")
    p = np.repeat(d["barge"][early, None].astype("d"), z.shape[1], 1)
    timed = d["timed"][early]
    p[timed] = 1. / (1. + np.exp(-z[timed]))
    return p


def candidate_stop(d, weight, bias):
    """Stops for each candidate column: the parent's 500 and 800 ms stops plus the new 300 ms stops."""
    early = d["ms"] == 300
    p = early_barge(d, weight, bias)
    stop = np.repeat(parent_stop(d)[:, None], p.shape[1], 1)
    stop[early] = d["allowed"][early, None] & (p >= d["threshold"])
    return stop


def score(d, stop):
    first = first_stops(d["case"], stop, len(d["target"]))
    return outcomes(d["target"], d["case"], d["at"], d["onset"], first)


def outcomes(target, case, at, onset, first):
    """Counts per candidate column, scored as eval/paired_device.py scores the first stop.

    `at` is the read's emission time and `onset` the estimated caller onset, both
    in ms relative to the labelled onset. Returns the counts and the median
    delay of timely stops.
    """
    take = np.asarray(target) == "take"
    aligned = (onset >= -150) & (onset <= 350) & (at >= 0) & (at <= 1000)
    reachable = np.zeros(len(take), bool)
    reachable[case[aligned]] = True
    stopped = first >= 0
    row = np.where(stopped, first, 0)
    on_time = stopped & aligned[row]
    t = take[:, None]
    result = dict(timely=(stopped & t & on_time).sum(0), false=(stopped & ~t).sum(0),
                  mistimed=(stopped & t & ~on_time).sum(0),
                  aligned_miss=(~stopped & t & reachable[:, None]).sum(0),
                  other_miss=(~stopped & t & ~reachable[:, None]).sum(0),
                  quiet=(~stopped & ~t).sum(0), pre=(stopped & (at[row] < 0)).sum(0))
    delay = np.where(stopped & t & on_time, at[row], np.nan)
    with np.errstate(all="ignore"):
        median = np.where(np.isnan(delay).all(0), np.nan,
                          np.nanmedian(np.where(np.isnan(delay).all(0), 0., delay), axis=0))
    return result, median


ANCHORS = ("floor_dense", "open_yap_floor", "otospeech_280h")
DEVELOPMENT = ("device", "synthetic", "partner", "dry", "double", "pure", "echo")
BLOCKS = ((), (0,), (1,), (2,), (3,), (4,), (5,), (0, 4), (1, 5), (0, 1, 2, 3, 4, 5))
COLUMNS = 27
BLOCK = 192
RIDGES = (.05, .6, 5.)


def subset(d, keep):
    """The reads of the kept cases, with cases renumbered in order."""
    keep = np.asarray(keep, bool)
    rows = keep[d["case"]]
    number = np.cumsum(keep) - 1
    out = {k: v[rows] for k, v in d.items() if isinstance(v, np.ndarray) and len(v) == len(d["case"])}
    out.update({k: d[k][keep] for k in ("key", "source", "target", "held")}, threshold=d["threshold"])
    out["case"] = number[d["case"][rows]]
    return out


def on_time(d):
    return (d["onset"] >= -150) & (d["onset"] <= 350) & (d["at"] >= 0) & (d["at"] <= 1000)


def examples(sets):
    """Reachable 300 ms reads of the training calls outside the held calls, as the fit sees them."""
    xs, ys, sources, reach = [], [], [], []
    for j, d in enumerate(sets):
        first = first_stops(d["case"], parent_stop(d), len(d["target"]))[:, 0]
        before = first[d["case"]]
        reachable = (before < 0) | (before > np.arange(len(d["case"])))
        rows = (d["ms"] == 300) & d["timed"] & d["allowed"] & ~d["held"][d["case"]]
        xs.append(d["features"][rows])
        ys.append((d["target"][d["case"]] == "take")[rows] & on_time(d)[rows])
        sources.append(np.full(rows.sum(), j))
        reach.append(reachable[rows])
    return np.vstack(xs).astype("d"), np.concatenate(ys), np.concatenate(sources), np.concatenate(reach)


def directions(x, y, source, reachable, parent):
    """Closed-form ridge readouts on the frozen features, each a score whose threshold is chosen later.

    Mass is balanced per training set and class; unreachable reads, after a
    500 or 800 ms stop, count a sixth.
    """
    mass = np.where(reachable, 1., 1/6)
    mass = mass / np.bincount(2*source + y, weights=mass)[2*source + y]
    mass /= mass.sum()
    sign = 2.*y - 1
    start = x @ parent[0] + parent[1]
    found = [(dict(kind="parent500"), parent[0], parent[1])]
    for blocks in BLOCKS:
        ids = np.r_[0:COLUMNS, *[COLUMNS + BLOCK*b + np.arange(BLOCK) for b in blocks]].astype(int)
        a = x[:, ids]
        center = mass @ a
        scale = 1. / np.maximum(.025, np.sqrt(mass @ (a - center)**2))
        z = (a - center) * scale
        cov = (z.T * mass) @ z
        targets = dict(label=sign, margin=sign*np.clip(1.5 - sign*start, 0., 3.))
        rhs = z.T @ (mass[:, None] * np.column_stack(list(targets.values())))
        for ridge in RIDGES:
            beta = np.linalg.solve(cov + ridge*np.eye(len(ids)), rhs) * scale[:, None]
            for j, kind in enumerate(targets):
                w = np.zeros(WIDTH)
                w[ids] = beta[:, j]
                b = mass @ np.column_stack(list(targets.values()))[:, j] - center @ beta[:, j]
                if kind == "margin":
                    w, b = parent[0] + w, parent[1] + b
                found.append((dict(kind=kind, blocks=list(blocks), ridge=ridge), w, b))
    return found


def thresholds(score, y, count=24):
    """Cut points from the confident end of the positive scores down to the median."""
    positive = np.sort(score[y])[::-1]
    if not len(positive):
        return np.array([np.inf])
    top = max(1, len(positive)//2)
    return np.unique(positive[np.unique(np.linspace(0, top - 1, count).astype(int))])


def candidates(train):
    """(recipe, weight, bias) for every direction and cut point. barge_in crosses 0.5 at the cut."""
    x, y, source, reachable = examples(train)
    weight, bias = parent_columns()
    out = []
    for recipe, w, b in directions(x, y, source, reachable, (weight[:, LIVE[500]], bias[LIVE[500]])):
        s = x @ w + b
        for cut in thresholds(s[reachable], y[reachable]):
            out.append((dict(recipe, cut=float(cut)), w, b - cut))
    return out


def table(d, weight, bias, base):
    """Counts and delay changes of candidate columns against the parent on the same capture."""
    stop = candidate_stop(d, weight, bias)
    counts, median = score(d, stop)
    first = first_stops(d["case"], stop, len(d["target"]))
    parent = first_stops(d["case"], base, len(d["target"]))[:, 0]
    ok = on_time(d)
    take = d["target"] == "take"
    def timely_at(f):
        row = np.where(f >= 0, f, 0)
        return np.where((f >= 0) & ok[row] & (take if f.ndim == 1 else take[:, None]), d["at"][row], np.nan)
    was, now = timely_at(parent), timely_at(first)
    saved = np.nansum(np.where(~np.isnan(was)[:, None] & ~np.isnan(now), was[:, None] - now, 0.), 0)
    return counts, median, saved


def plain(counts, median, saved, k):
    return dict({c: int(v[k]) for c, v in counts.items()}, median_ms=float(median[k]), saved_ms=float(saved[k]))


def select(train, found):
    """Choose on the held training calls only: no set may lose a timely stop or gain a false or mistimed one."""
    weight = np.column_stack([w for _, w, _ in found])
    bias = np.array([b for _, _, b in found])
    merit = np.zeros(len(found))
    passed = np.ones(len(found), bool)
    held = {}
    for name, d in zip(ANCHORS, train):
        h = subset(d, d["held"])
        base = parent_stop(h)
        before, median = score(h, base[:, None])
        counts, now, saved = table(h, weight, bias, base)
        delta = {c: counts[c] - before[c][0] for c in counts}
        passed &= (delta["timely"] >= 0) & (delta["false"] <= 0) & (delta["mistimed"] <= 0)
        merit += saved + 500*delta["timely"]
        held[name] = (before, median, counts, now, saved)
    order = np.argsort(-np.where(passed, merit, -np.inf), kind="stable")
    return order, passed, merit, held


def development(weight, bias):
    """Every development set: today's two reads against three reads with the candidate column."""
    result = {}
    for name in DEVELOPMENT:
        two, three = load(name, 2), load(name, 3)
        if not np.array_equal(two["key"], three["key"]):
            raise ValueError("different trials " + name)
        before, median = score(two, parent_stop(two)[:, None])
        same, same_median = score(three, parent_stop(three)[:, None])
        counts, now, saved = table(three, weight[:, None], np.atleast_1d(bias), parent_stop(three))
        result[name] = dict(today=plain(before, median, np.zeros(1), 0),
                            three_reads_parent_only=plain(same, same_median, np.zeros(1), 0),
                            candidate=plain(counts, now, saved, 0))
    return result


def choose(pool):
    """The plan's choice on the validation calls: the column that keeps every development count and saves the most.

    pool "all" weighs every fitted column, as the plan says; pool "training" only
    those that also passed the held training calls. Either way the counts flatter
    the column, and only the fresh calls of step 8 can confirm it.
    """
    if json.loads((OUT/"fit.json").read_text())["chosen"] is not None:
        raise ValueError("the training choice already passed")
    train = [load(name, 3) for name in ANCHORS]
    found = candidates(train)
    _, passed, merit, _ = select(train, found)
    ids = np.flatnonzero(passed) if pool == "training" else np.arange(len(found))
    weight = np.column_stack([found[k][1] for k in ids])
    bias = np.array([found[k][2] for k in ids])
    ok = np.ones(len(ids), bool)
    total = np.zeros(len(ids))
    sets = {}
    for name in DEVELOPMENT:
        two, three = load(name, 2), load(name, 3)
        before, median = score(two, parent_stop(two)[:, None])
        counts, now, saved = table(three, weight, bias, parent_stop(three))
        ok &= ((counts["timely"] >= before["timely"][0]) & (counts["false"] <= before["false"][0])
               & (counts["mistimed"] <= before["mistimed"][0]))
        if name == "device":
            ok &= now < median[0]
        total += saved
        sets[name] = (before, median, counts, now, saved)
    ranked = [int(j) for j in np.argsort(-np.where(ok, total, -np.inf), kind="stable")[:int(ok.sum())]]
    report = dict(parent=PARENT_SHA, probe=sha(PROBE), code=sha(Path(__file__)), pool=pool, weighed=len(ids),
                  development_passed=int(ok.sum()),
                  passing=[dict(found[ids[j]][0], saved_ms=float(total[j]), held_training_passed=bool(passed[ids[j]]),
                                device_median_ms=float(sets["device"][3][j])) for j in ranked[:10]])
    if ranked:
        j = ranked[0]
        _, w, b = found[ids[j]]
        report.update(recipe=found[ids[j]][0], held_training_passed=bool(passed[ids[j]]),
                      training_merit=float(merit[ids[j]]), saved_ms=float(total[j]),
                      development={n: dict(today=plain(v[0], v[1], np.zeros(1), 0), candidate=plain(v[2], v[3], v[4], j))
                                   for n, v in sets.items()})
        with (OUT/f"column-{pool}.npz").open("xb") as f:
            np.savez(f, weight=w.astype(np.float32), bias=np.float32(b))
        report["column"] = sha(OUT/f"column-{pool}.npz")
    with (OUT/f"choice-{pool}.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("development", "passing")}), flush=True)
    for p in report["passing"]:
        print("  passing", json.dumps(p), flush=True)
    for n, r in report.get("development", {}).items():
        print(" ", n, {k: (r["today"][k], r["candidate"][k]) for k in ("timely", "false", "mistimed", "median_ms")},
              "saved", round(r["candidate"]["saved_ms"]), flush=True)
    return report


def passes(dev):
    for r in dev.values():
        a, b = r["today"], r["candidate"]
        if b["timely"] < a["timely"] or b["false"] > a["false"] or b["mistimed"] > a["mistimed"]:
            return False
    device = dev["device"]
    return device["candidate"]["median_ms"] < device["today"]["median_ms"]


def fit():
    train = [load(name, 3) for name in ANCHORS]
    found = candidates(train)
    order, passed, merit, held = select(train, found)
    print("candidates", len(found), "pass on held training calls", int(passed.sum()), flush=True)
    report = dict(parent=PARENT_SHA, probe=sha(PROBE), code=sha(__file__), candidates=len(found),
                  passed_training=int(passed.sum()), captures={n: sha(OUT/f"{n}-3.npz") for n in ANCHORS})
    shown = []
    for k in order[:5]:
        if not passed[k]:
            break
        recipe, w, b = found[k]
        dev = development(w, b)
        shown.append(dict(recipe=recipe, merit=float(merit[k]),
                          held={n: dict(today=plain(v[0], v[1], np.zeros(1), 0), candidate=plain(v[2], v[3], v[4], k))
                                for n, v in held.items()},
                          development=dev, passes=passes(dev)))
        print(json.dumps(shown[-1]["recipe"]), "development passes:", shown[-1]["passes"], flush=True)
        for n, r in dev.items():
            print(" ", n, {k2: (r["today"][k2], r["candidate"][k2]) for k2 in ("timely", "false", "mistimed", "median_ms")},
                  "saved", round(r["candidate"]["saved_ms"]), flush=True)
    report["shown"] = shown
    # The top candidate on the held training calls is the only one that can ship; the others are shown for information.
    best = 0 if shown and shown[0]["passes"] else None
    report["chosen"] = best
    if best is not None:
        _, w, b = found[order[best]]
        with (OUT/"column.npz").open("xb") as f:
            np.savez(f, weight=w.astype(np.float32), bias=np.float32(b))
        report["column"] = sha(OUT/"column.npz")
    with (OUT/"fit.json").open("x") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["probe", "fit", "choose"])
    parser.add_argument("--pool", choices=["all", "training"], default="all")
    args = parser.parse_args()
    step = args.step
    if step == "probe":
        print(PROBE, probe())
    elif step == "fit":
        fit()
    else:
        choose(args.pool)


if __name__ == "__main__":
    main()
