"""Follow-up timer for Full. Keep the network, 1.5 s ceiling and hold rule fixed."""
import json
import numpy as np
from .full_policy import REPLAY
from .full_records import OUT, ROOT, FIT
from .record_reads import CHECK
from .repeated import timers, smart, describe, load


def main():
    sets = {n: load(REPLAY, ROOT, n)[0] for n in (*FIT, CHECK)}
    limits = {n: describe(d, smart(d)) for n, d in sets.items()}
    thresholds = np.arange(30, 96) / 100
    best, rule = np.inf, None
    for slope in (0., .25, .5, .75, 1., 1.5, 2., 3., 4.):
        relative = []
        valid = np.ones(len(thresholds), dtype=bool)
        for n, d in sets.items():
            a = timers(d.scores[:, :, 0], d.scores[:, :, 1], thresholds, slope)
            sent = a / 1000 < d.pause[:, None]
            delay = np.where(sent, a, 1500)[d.end]
            valid &= (delay.mean(0) <= min(710, limits[n]["mean_ms"])) & (
                (delay <= 500).mean(0) >= limits[n]["by_500"] / limits[n]["ends"] - .05)
            relative.append((sent[~d.end].sum(0) - limits[n]["cuts"]) / limits[n]["mid"])
        loss = np.where(valid, np.mean(relative, 0) + np.maximum(0, np.max(relative, 0)), np.inf)
        i = int(loss.argmin())
        if loss[i] < best:
            best = loss[i]
            rule = dict(end_of_turn_threshold=float(thresholds[i]), silence_slope=slope,
                        reply_timeout_ms=1500, barge_in_threshold=.5)
    if rule is None:
        raise ValueError("no rule qualifies")
    result = dict(policy=rule, development={},
                  plan="Next 50 per session by ID hash, skipping first 50, same 26 conversations. "
                       "Exploratory. Compare paired mean delay and cut-ins with Smart Turn, no test split.")
    for n, d in sets.items():
        a = timers(d.scores[:, :, 0], d.scores[:, :, 1],
                   np.array([rule["end_of_turn_threshold"]]), rule["silence_slope"])[:, 0]
        result["development"][n] = {"smart": limits[n], "full": describe(d, a)}
    with (OUT / "timing.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(result)


if __name__ == "__main__":
    main()
