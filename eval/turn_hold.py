"""Isolate continuation from the silence score and hard timeout on development calls.

Run under PYTHONPATH=training:python. No training or held call reads. The production
decision and deadline functions are used verbatim. The clock here is ideal, before
32 ms live packet rounding, queueing and provider latency.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from cuewise import Cuewise
from cuewise.cue import decide, reply_after_ms
from model import parent_reads as P
from model.integrity import sha
from model.repeated import Replay, describe, paired


def at_reads(values, policy):
    deadlines = np.full(len(values), policy.timeout_ms or np.inf, dtype=float)
    for j, now in enumerate(P.READS):
        for i in np.flatnonzero(np.isfinite(values[:, j, 0]) & (deadlines > now)):
            probs = dict(end_of_turn=float(values[i, j, 0]), will_continue=float(values[i, j, 1]))
            if decide(probs, policy, False, now) == "end_turn":
                deadlines[i] = now
            else:
                due = reply_after_ms(probs, policy)
                deadlines[i] = due if due is not None else np.inf
    if not np.isfinite(deadlines).all():
        raise ValueError("unbounded policy")
    return deadlines


def data(out, root, name):
    rows = P.select(root / "manifests" / name / "val.jsonl")
    scores = P.saved(out, name, rows, root, P.PARENT)
    return Replay(np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in rows]),
                  np.array([r["end_of_turn"] for r in rows]), scores,
                  np.array([f'{name}/{r["session"]}' for r in rows]))


def metrics(pool, times):
    baseline = times["parent"]
    hit_ceiling = pool.end & (baseline == 1500) & (pool.pause > 1.5)
    missed = pool.end & (baseline/1000 >= pool.pause)
    results = {}
    for name, at in times.items():
        row = describe(pool, at)
        sent = at / 1000 < pool.pause
        row["ceiling_1500"] = int((pool.end & sent & (at >= 1500)).sum())
        row["mid_before_parent"] = int((~pool.end & sent & (baseline / 1000 >= pool.pause)).sum())
        row["replies_earlier"] = int((pool.end & sent & (at < baseline)).sum())
        row["recovered_misses"] = int((missed & sent).sum())
        row["previous_timeouts_earlier"] = int((hit_ceiling & (at < baseline)).sum())
        row["previous_timeouts_saved_ms"] = (round(float((baseline-at)[hit_ceiling].mean()), 3)
                                             if hit_ceiling.any() else None)
        if name != "parent":
            row["versus_parent"] = paired(pool, at, baseline)
        results[name] = row
    return results


def matched_timer(pool, target):
    """Nearest mean wait with the same missed-ending penalty as the policy."""
    pauses = np.sort(pool.pause[pool.end])
    ms = np.arange(200, 1501)
    missed = np.searchsorted(pauses, ms / 1000., side="right")
    means = ms + (1500-ms)*missed/len(pauses)
    return int(ms[np.argmin(np.abs(means - target))])


def report(out=Path("runs/delay-plan/reads"), root=Path("training/data")):
    # The historical control always used a 1500 ms hold. Pin it across SDK changes.
    current = Cuewise.load(P.PARENT).policy
    parent = replace(current, max_hold_ms=1500)
    policies = dict(parent=parent, hold_800=replace(parent, max_hold_ms=800),
                    hold_1000=replace(parent, max_hold_ms=1000),
                    no_hold=replace(parent, max_hold_ms=0), current=current,
                    cap_800=replace(parent, reply_timeout_ms=800, max_hold_ms=800),
                    cap_1000=replace(parent, reply_timeout_ms=1000, max_hold_ms=1000))
    result = dict(model=sha(P.PARENT), policy={n:vars(p) for n,p in policies.items()},
                  program=sha(__file__), reads=list(P.READS), sets={})
    pools, times = [], []
    for name in P.FIT:
        pool = data(out, root, name)
        at = {n:at_reads(pool.scores, p) for n,p in policies.items()}
        at["smart_one"] = np.where(pool.scores[:, 0, -1] > .5, 200., 1500.)
        at["timer_800"] = np.full(len(pool.end), 800.)
        ms = matched_timer(pool, describe(pool, at["parent"])["mean_ms"])
        at["timer_matched"] = np.full(len(pool.end), ms)
        result["sets"][name] = metrics(pool, at)
        result["sets"][name]["timer_matched"]["timer_ms"] = ms
        pools.append(pool)
        times.append(at)
    pool = Replay(*(np.concatenate([getattr(x, field) for x in pools]) for field in vars(pools[0])))
    result["conversations"] = len(np.unique(pool.session))
    result["sets"]["pooled"] = metrics(pool, {n:np.concatenate([x[n] for x in times]) for n in times[0]})
    before = np.concatenate([x["parent"] for x in times])
    result["forced_reply"] = {}
    for ms in (200,350,500,700,800,1000,1200,1500):
        # Every mid-turn pause still silent at the cap would be cut short.
        # A cap alone cannot undo cuts made before it.
        remains = (~pool.end) & (pool.pause > ms/1000)
        old = (~pool.end) & (pool.pause > before/1000)
        result["forced_reply"][ms] = dict(minimum_cuts=int(remains.sum()),
                                         cuts_with_parent=int((old | remains).sum()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/delay-plan/continuation.json"))
    args = parser.parse_args()
    result = report()
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
    for label, row in result["sets"]["pooled"].items():
        print(label, {k:v for k,v in row.items() if k != "versus_parent"})

