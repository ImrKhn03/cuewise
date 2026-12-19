"""Select repeated-read policies on fresh INT8 validation scores. Freeze before confirmation."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .record_reads import FIT, CHECK, READS, GRAPHS, select, identity
from .integrity import sha, fingerprint, SplitGuard

ALPHAS = (0.125, 0.25, 0.5, 1.)
SLOPES = (0., .5, 1., 1.5, 2., 3., 4., 6., 9.)
LEVELS = np.arange(-30, 81) / 10


@dataclass
class Replay:
    pause: np.ndarray
    end: np.ndarray
    scores: np.ndarray
    session: np.ndarray

    def margin(self, ms):
        scores = self.scores.copy()
        scores[self.pause[:, None] <= (np.array(READS) + ms) / 1000] = np.nan
        return Replay(self.pause, self.end, scores, self.session)


def load(folder, root, name):
    rows = select(root / "manifests" / name / "val.jsonl", 50 if name == CHECK else None)
    path = folder / f"{name}.npz"
    info = json.loads(path.with_suffix(".json").read_text())
    if info.pop("cache_sha256") != sha(path) or info != identity(rows, root):
        raise ValueError(f"stale reads for {name}")
    with np.load(path, allow_pickle=False) as saved:
        scores = saved["scores"].astype(float)
        if saved["key"].item() != fingerprint(info) or int(saved["done"]) != len(rows):
            raise ValueError(f"incomplete reads for {name}")
    pause = np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in rows])
    expected = np.repeat((pause[:, None] > np.array(READS) / 1000)[:, :, None], 5, axis=2)
    expected[:, 1:, 4] = False
    if (scores.shape != expected.shape or not np.all(np.isnan(scores[~expected]))
            or not np.all((scores[expected] >= 0) & (scores[expected] <= 1))):
        raise ValueError(f"invalid scores for {name}")
    return Replay(pause, np.array([r["end_of_turn"] for r in rows]), scores,
                  np.array([r["session"] for r in rows])), rows


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def projected(data, name, alpha):
    col = {"full": 0, "fast": 2}[name]
    p, q = data.scores[:, :, col], data.scores[:, :, col + 1]
    if alpha:
        p = 1 / (1 + np.exp(alpha * logit(q, 1e-8) - logit(p, 1e-8)))
    return p, q


def timers(p, q, thresholds, slope, hold=1500):
    """One column per threshold. A timer at the current read has already fired."""
    targets = logit(thresholds)
    at = np.full((len(p), len(thresholds)), 1500.)
    for j, now in enumerate(READS):
        value = p[:, j, None]
        due = np.ceil((targets - logit(value)) / slope * 1000) if slope else np.inf
        due = np.clip(np.where(value >= thresholds, now, due), now, 1500)
        due = np.where(q[:, j, None] >= .5, hold, due)
        at = np.where(np.isfinite(value) & (at > now), due, at)
    return at


def outcomes(data, at):
    replied = at / 1000 < data.pause[:, None]
    cuts = replied[~data.end].sum(axis=0)
    # Follow the engine benchmark's fixed 1500 ms penalty for missed ends.
    # The longer hold ablation also charges the full wait if it misses an end.
    delay = np.where(replied, at, np.maximum(1500, at))[data.end]
    return cuts, delay.mean(axis=0)


def describe(data, at):
    sent = at / 1000 < data.pause
    delay = np.where(sent, at, np.maximum(1500, at))[data.end]
    return dict(cuts=int(sent[~data.end].sum()), mid=int((~data.end).sum()),
                ends=len(delay), missed=int((~sent[data.end]).sum()), mean_ms=round(float(delay.mean()), 3),
                p90_ms=float(np.percentile(delay, 90)), by_500=int((delay <= 500).sum()))


def smart(data):
    return np.where(data.scores[:, 0, 4] > .5, 200., 1500.)


def current(name):
    config = json.loads(GRAPHS[name].with_suffix("").with_suffix(".export.json").read_text())
    return config["temperatures"]["end_of_turn"], dict(alpha=0., threshold=config["end_of_turn_threshold"],
                                                      slope=config["silence_slope"])


def choose(sets, name):
    temperature, existing = current(name)
    result = {"current": existing}
    limits = {n: describe(d, smart(d))["cuts"] for n, d in sets.items()}
    for arm, alphas in [("settings", (0.,)), ("copy", ALPHAS)]:
        best = {}
        for alpha in alphas:
            paired = {n: projected(d, name, alpha) for n, d in sets.items()}
            levels = np.round(1 / (1 + np.exp(-LEVELS / temperature)), 4)
            for raw in SLOPES:
                slope = round(raw / temperature, 4)
                scores = {n: outcomes(d, timers(*paired[n], levels, slope)) for n, d in sets.items()}
                for omit in (None, *sets):
                    use = [n for n in sets if n != omit]
                    feasible = np.all([scores[n][0] <= limits[n] for n in use], axis=0)
                    means = np.mean([scores[n][1] for n in use], axis=0)
                    if not feasible.any():
                        continue
                    idx = int(np.argmin(np.where(feasible, means, np.inf)))
                    if omit not in best or means[idx] < best[omit][0]:
                        best[omit] = (means[idx], dict(alpha=alpha, threshold=float(levels[idx]), slope=slope))
        if len(best) != 1 + len(sets):
            raise ValueError(f"no eligible {name} {arm} rule")
        result[arm] = best[None][1]
        result[arm + "_loo"] = {n: best[n][1] for n in sets}
    return result


def simulate(data, name, policy, hold=1500):
    scores = projected(data, name, policy["alpha"])
    return timers(*scores, np.array([policy["threshold"]]), policy["slope"], hold)[:, 0]


def paired(data, a, b):
    """Difference A minus B. Resample conversations to keep paired pauses together."""
    sessions, index = np.unique(data.session, return_inverse=True)
    rng = np.random.default_rng(20261213)
    weights = rng.multinomial(len(sessions), np.full(len(sessions), 1 / len(sessions)), 4000)

    def interval(mask, diff):
        counts = np.bincount(index[mask], minlength=len(sessions))
        total = np.bincount(index[mask], weights=diff[mask], minlength=len(sessions))
        n = weights @ counts
        values = (weights @ total)[n > 0] / n[n > 0]
        return [round(float(x), 3) for x in np.percentile(values, [2.5, 97.5])]

    ca, cb = a / 1000 < data.pause, b / 1000 < data.pause
    return {"cut_pp_95": interval(~data.end, 100. * ca - 100. * cb),
            "mean_ms_95": interval(data.end, np.where(ca, a, 1500) - np.where(cb, b, 1500))}


def compare(data, choices, domain):
    result = {"smart": describe(data, smart(data)), "sessions": len(set(data.session))}
    for wait in (300, 500, 800, 1500):
        result[f"fixed_{wait}"] = describe(data, np.full(len(data.end), wait))
    for model, policies in choices.items():
        report = result[model] = {}
        for arm in ("current", "settings", "copy"):
            rule = policies[arm]
            report[arm] = describe(data, simulate(data, model, rule))
            report[arm + "_extended"] = describe(data, simulate(data, model, rule, 2000))
            if arm != "current" and domain in FIT:
                report[arm + "_loo"] = describe(data, simulate(data, model, policies[arm + "_loo"][domain]))
        report["copy_only"] = describe(data, simulate(data, model, {**policies["current"],
                                                                   "alpha": policies["copy"]["alpha"]}))
        if domain == CHECK:
            times = {k: simulate(data, model, policies[k]) for k in ("current", "settings", "copy")}
            report["intervals"] = {f"{a}_minus_{b}": paired(data, times[a], times[b])
                                   for a, b in (("settings", "current"), ("copy", "settings"), ("copy", "current"))}
            report["passed"] = {arm: report[arm]["cuts"] < result["smart"]["cuts"]
                                and report[arm]["mean_ms"] < report["current"]["mean_ms"]
                                for arm in ("settings", "copy")}
            report["passed"]["copy"] &= (report["copy"]["cuts"] <= report["settings"]["cuts"]
                                          and report["copy"]["mean_ms"] < report["settings"]["mean_ms"])
    return result


def inputs(folder):
    return {p.name: sha(p) for p in [Path(__file__), *(folder / f"{n}.json" for n in FIT),
                                     *(folder / f"{n}.npz" for n in FIT),
                                     *(GRAPHS[n].with_suffix("").with_suffix(".export.json") for n in ("full", "fast"))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    folder, root = args.out, args.data_dir
    fit_path = folder / "fit.json"
    path = folder / "confirmation.json" if args.confirm else fit_path
    if path.exists():
        parser.error(f"refusing to overwrite {path}")
    versions = inputs(folder)
    if args.confirm:
        fit = json.loads(fit_path.read_text())
        if fit["inputs"] != versions:
            raise ValueError("changed selection inputs")
        choices = fit["choices"]
        data, rows = load(folder, root, CHECK)
        sets = {CHECK: data}
        guard = SplitGuard(rows)
        for n in FIT:
            guard.check([root / "manifests" / n / "val.jsonl"])
        versions.update(confirmation=sha(folder / f"{CHECK}.npz"), frozen_fit=sha(fit_path))
    else:
        sets = {n: load(folder, root, n)[0] for n in FIT}
        choices = {name: choose(sets, name) for name in ("full", "fast")}
    report = dict(inputs=versions, choices=choices,
                  scores={n: compare(d, choices, n) for n, d in sets.items()},
                  margin30={n: compare(d.margin(30), choices, n) for n, d in sets.items()})
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(path, choices)


if __name__ == "__main__":
    main()
