"""Fit a repeated-read timer at Smart Turn's mean delay, protecting quick responses."""
import json
import numpy as np

from .full_records import FIT, ROOT, OUT, turn_rows, unpack
from .integrity import sha
from .repeated import load, smart, describe, timers

REPLAY = OUT.parent / "repeated-v08"


def choose(sets):
    limits = {n: describe(d, smart(d)) for n, d in sets.items()}
    best, choice = np.inf, None
    grid = np.arange(20, 96) / 100
    for slope in (0., .25, .5, .75, 1., 1.5, 2., 3., 4.):
        rates, delays, early = [], [], []
        for n, d in sets.items():
            a = timers(d.scores[:, :, 0], d.scores[:, :, 1], grid, slope)
            sent = a / 1000 < d.pause[:, None]
            delay = np.where(sent, a, 1500)[d.end]
            rates.append(sent[~d.end].mean(0))
            delays.append(delay.mean(0) - limits[n]["mean_ms"])
            early.append((delay <= 500).mean(0) - limits[n]["by_500"] / limits[n]["ends"])
        feasible = (np.max(delays, axis=0) <= 0) & (np.min(early, axis=0) >= -.05)
        loss = np.where(feasible, np.mean(rates, axis=0), np.inf)
        i = int(loss.argmin())
        if loss[i] < best:
            best = loss[i]
            choice = dict(threshold=float(grid[i]), slope=slope)
    if choice is None:
        raise ValueError("no policy meets delay and 500ms requirements")
    return choice


def main():
    sets = {n: load(REPLAY, ROOT, n)[0] for n in FIT}
    for n, d in sets.items():
        p = unpack(OUT / f"{n}.npz", turn_rows(n))
        for j, name in enumerate(("end_of_turn", "will_continue")):
            np.testing.assert_allclose(p[name], d.scores[:, 0, j], atol=1e-5)
    rule = choose(sets)
    report = dict(rule=rule, fit={}, sources={n: sha(REPLAY / f"{n}.npz") for n in FIT})
    for n, d in sets.items():
        at = timers(d.scores[:, :, 0], d.scores[:, :, 1], np.array([rule["threshold"]]), rule["slope"])[:, 0]
        report["fit"][n] = dict(smart=describe(d, smart(d)), candidate=describe(d, at))
    with (OUT / "policy.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
