"""Compare no-hold timing policies on identical, continuous caller-only VAD events.

The archived control must reproduce every original decision, including on
unmatched pauses, before comparing the new settings. No deployment changes.
"""
from dataclasses import replace
import json
import numpy as np
import onnxruntime as ort
from cuewise import Cuewise
from model import turn_finish as F
from model.integrity import sha, dataset_key
import turn_finish_reads as R
import turn_vad_clock as V
import turn_smart_vad as S
from turn_packets import predict, EARLY

NAMES = ("historical", "current", "cap_800", "read_480", "due_first", "weights")
COMPARISONS = NAMES + ("smart_one", "timer_800", "matched_timer")


def decisions(events, values, policy, w):
    if policy.max_hold_ms or policy.timeout_ms != 1500:
        raise ValueError("expected the new Full default")
    old = replace(policy, max_hold_ms=1500)
    cap = replace(policy, reply_timeout_ms=800)
    result = []
    for (end,until), state in zip(events, values, strict=True):
        end, until = int(end), int(until)
        pause = (until-end)/1000

        def read(ms):
            p,q = state[R.TICKS.index(ms),:2]
            if not np.isfinite(p+q):
                raise ValueError("read past resumption")
            return float(p),float(q),None

        def edited(ms):
            p, q, _ = read(ms)
            correction = state[R.TICKS.index(ms),2:] @ w[:-1] + w[-1]
            return float(1/(1+np.exp(-F.logit(p)-correction))),q,None

        # In the current console a 501 ms deadline can be replaced by the
        # scheduled 500 ms read on arrival of the 512 ms packet. Compare
        # giving the already elapsed deadline priority on this packet.
        times = [predict(read, old, pause, None), predict(read, policy, pause, None),
                 predict(read, cap, pause, None), predict(read, policy, pause, None, EARLY),
                 predict(read, policy, pause, None, R.TICKS[:4]), predict(edited, policy, pause, None)]
        result.append((end,[end+t if end+t < until else None for t in times]))
    return result


def collect(rows, events, delays):
    origins = [r["decision_time"]*1000 for r in rows]
    matched = V.match(origins, [e for e,_ in events])
    for i,r in enumerate(rows):
        if not r["end_of_turn"]:
            continue
        limit = r.get("pause_s")
        limit = np.inf if limit is None else limit*1000
        times = events[matched[i]][1] if i in matched else [None]*len(delays)
        for name,at in zip(delays,times,strict=True):
            ms = at-origins[i] if at is not None else np.inf
            delays[name].append(ms if 0 <= ms < limit else np.nan)


def matched_timer(tracks):
    """Choose one fixed timer per set, closest in mean including missed ends."""
    candidates = np.arange(224, 1505, 32)
    costs = np.zeros_like(candidates, dtype=float)
    target = 0.
    for rows, events, fired, _ in tracks:
        times = [r["decision_time"]*1000 for r in rows]
        matched = V.match(times, events[:,0])
        for i,j in matched.items():
            if not rows[i]["end_of_turn"]:
                continue
            begin, until = events[j]
            pause = rows[i].get("pause_s")
            limit = np.inf if pause is None else pause*1000
            actual = fired[j][1][NAMES.index("current")]
            ms = actual - times[i] if actual is not None else np.inf
            target += ms if 0 <= ms < limit else 1504
            waits = begin + candidates - times[i]
            valid = (begin + candidates < until) & (waits >= 0) & (waits < limit)
            costs += np.where(valid, waits, 1504)
    # Unmatched endings have the same penalty for every system.
    return int(candidates[np.argmin(np.abs(costs-target))])


def comparators(events, fired, smart, timer):
    for (end,until), (_,times), p in zip(events, fired, smart, strict=True):
        for ms in (224 if p > .5 else 1504, 800, timer):
            times.append(int(end+ms) if end+ms < until else None)


def summarize(samples, counts):
    valid = np.array(samples, float)
    if np.isfinite(valid).sum() != counts["valid"]:
        raise ValueError("endpoint accounting")
    penalized = np.nan_to_num(valid, nan=1504.)
    return dict(**counts, mean_ms=round(float(penalized.mean()),2),
                p90_ms=round(float(np.percentile(penalized,90)),2),
                valid_mean_ms=round(float(np.nanmean(valid)),2))


def paired_changes(waits, sessions):
    """Descriptive paired latency intervals, resampling whole conversations."""
    keys, index = np.unique(sessions, return_inverse=True)
    rng = np.random.default_rng(20261219)
    weights = rng.multinomial(len(keys), np.full(len(keys), 1/len(keys)), 4000)
    counts = np.bincount(index)
    before = np.nan_to_num(waits["current"], nan=1504.)
    result = {}
    for name, values in waits.items():
        delta = np.nan_to_num(values, nan=1504.) - before
        differences = np.bincount(index, weights=delta)
        samples = (weights @ differences) / (weights @ counts)
        result[name] = dict(conversations=len(keys), faster=int((differences<0).sum()),
                            slower=int((differences>0).sum()), by_call_ms=(differences/counts).round(2).tolist(),
                            mean_change_ms_95=np.percentile(samples,[2.5,97.5]).round(2).tolist())
    return result


def run():
    ort.set_default_logger_severity(3)
    engine = Cuewise.load(R.B.SOURCE, threads=2)
    screen = json.loads((F.OUT/"screen.json").read_text())
    if (screen["code"] != sha(F.__file__) or screen["weights"] != sha(F.OUT/"correction.npz")
            or sha(R.B.SOURCE) != R.B.PARENT):
        raise ValueError("changed graph or projection")
    with np.load(F.OUT/"correction.npz", allow_pickle=False) as f:
        w = f["w"]
    report = dict(graph=R.B.PARENT, policy=vars(engine.policy), code=sha(__file__), reader=sha(R.__file__),
                  timer=sha(predict.__code__.co_filename), weights=screen["weights"], sets={})
    pooled = {k:[] for k in COMPARISONS}
    report["smart"] = sha(S.GRAPHS["smart"])
    report["matched_timer"] = {}
    sessions = []
    report["labels"] = {}
    reference = V.OUT if (V.OUT/"result.json").is_file() else R.B.DEST/"adaptive"
    control = json.loads((reference/"result.json").read_text())
    clock = sha(reference.parent/"clock.json")
    report["control"] = sha(reference/"result.json")
    for name in R.P.FIT:
        waits = {k:[] for k in COMPARISONS}
        totals = {}
        batch = []
        tracks = R.tracks(name)
        report["labels"][name] = dataset_key([r for rows in tracks.values() for r in rows], R.A.ROOT)
        for i,(path,rows) in enumerate(tracks.items()):
            events, state = R.read(name, i, path)
            fired = decisions(events, state, engine.policy, w)
            old = json.loads((reference/f"{name}-{i:02}.json").read_text())
            expected = dict(code=control["code"], graph=sha(R.B.MODEL), pcm=sha(path), clock=clock)
            if old["tag"] != expected or [[e,t[0]] for e,t in fired] != [[e,t[0]] for e,t in old["events"]]:
                raise ValueError(f"control mismatch {name} {i}")
            batch.append((rows, events, fired, S.scores(name, i, path)))
        timer = report["matched_timer"][name] = matched_timer(batch)
        for rows, events, fired, smart in batch:
            comparators(events, fired, smart, timer)
            collect(rows, fired, waits)
            sessions.extend(name+"/"+r["session"] for r in rows if r["end_of_turn"])
            group = V.evaluate(rows, fired, COMPARISONS)
            for k in COMPARISONS:
                counts = totals.setdefault(k, {})
                for field, value in group[k].items():
                    if field != "wait_sum_ms":
                        counts[field] = counts.get(field,0)+value
        report["sets"][name] = {k:summarize(waits[k], totals[k]) for k in COMPARISONS}
        for k in COMPARISONS:
            pooled[k].extend(waits[k])
        print(name, report["sets"][name], flush=True)
    report["paired_vs_current"] = paired_changes(pooled, sessions)
    totals = {k:{f:sum(s[k][f] for s in report["sets"].values()) for f in totals[k]} for k in COMPARISONS}
    report["pooled"] = {k:summarize(pooled[k], totals[k]) for k in COMPARISONS}
    print(report["pooled"])
    with (F.OUT/"adaptive.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()
