"""Paired audio checks of the complete exported model using separate validation examples."""
import json
import numpy as np

from cuewise import Cuewise
from model.full_records import OUT, GRAPH, ROOT, FLOOR, records, guard, sample
from model.full_skills import clips, probe_rows
from model.integrity import sha, dataset_key
from model.metrics import auroc


def checks():
    used = probe_rows()
    groups = {}
    for name in (*FLOOR, "open_yap_rate", "smart_turn", "smart_turn_hin", "echo"):
        skip = {r["id"] for r in used[name]}
        pool = [r for r in records(name) if r["id"] not in skip]
        if name in FLOOR:
            pool = [r for r in pool if r["overlap_class"] in ("backchannel", "barge_in")]
        rows = sample(pool, 384 if name == "echo" else 192)
        groups[name] = rows
        if name in FLOOR:
            groups[name + "_mixed"] = rows
    name = "open_yap_silence"
    clean = sample([r for r in records(name) if r["event"] == "pause"], 160)
    groups[name] = groups[name + "_noise"] = clean
    for suffix in ("_g723", "_opus8k"):
        by_id = {r["id"]: r for r in records(name + suffix)}
        groups[name + suffix] = [by_id[r["id"]] for r in clean]
    return groups


def binary(y, scores):
    y = np.asarray(y, bool)
    p = np.array(scores)
    return dict(n=len(y), positives=int(y.sum()), auc=auroc(p, y), accuracy=float(((p >= .5) == y).mean()),
                recall=float((p[y] >= .5).mean()), fpr=float((p[~y] >= .5).mean()))


def measure(rows, answers, truth):
    report = {}
    for n in FLOOR:
        for k in (n, n + "_mixed"):
            items = answers[k]
            y = np.array(truth[k], bool)
            barge = np.array([c.barge_in for c in items])
            echo = np.array([c.echo for c in items])
            metrics = report[k] = {"barge": binary(y, barge),
                                   "backchannel": binary(~y, [c.backchannel for c in items])}
            for level in (.5, .7):
                interrupt = (barge >= level) & (echo < .5)
                metrics[f"policy_{level}"] = dict(caught=int(interrupt[y].sum()), false_stops=int(interrupt[~y].sum()),
                                                    interruptions=int(y.sum()), acknowledgments=int((~y).sum()))
    for n, code in [("smart_turn", "eng"), ("smart_turn_hin", "hin")]:
        report[n] = dict(complete=binary(truth[n], [c.sentence_complete for c in answers[n]]),
                         language_recall=float(np.mean([c.language == code for c in answers[n]])))
    rate = np.array(truth["open_yap_rate"])
    pred = np.array([c.speaking_rate for c in answers["open_yap_rate"]])
    report["rate"] = dict(n=len(rate), mae=float(np.abs(rate - pred).mean()), correlation=float(np.corrcoef(rate, pred)[0, 1]))
    for variant in ("g723", "opus8k", "noise"):
        a = answers["open_yap_silence"]
        b = answers["open_yap_silence_" + variant]
        report[variant] = binary([False] * len(a) + [True] * len(b),
                                 [getattr(c, "noise" if variant == "noise" else "phone_line") for c in a + b])
    report["echo"] = binary(truth["echo"], [c.echo for c in answers["echo"]])
    double = [c.echo for c, r in zip(answers["echo"], rows["echo"]) if r["kind"] == "double_talk"]
    report["echo"].update(double_talk=len(double), double_talk_false_echo=int((np.array(double) >= .5).sum()))
    return report


def main():
    output = OUT / "capabilities.json"
    if output.exists():
        raise FileExistsError(output)
    path = OUT / "cuewise-full-v09.int8.onnx"
    if sha(path) != json.loads((OUT / "build.json").read_text())["sha256"]:
        raise ValueError("candidate changed")
    groups = checks()
    guard(r for rows in groups.values() for r in rows)
    models = [Cuewise.load(p, threads=2) for p in (GRAPH, path)]
    if not models[0].languages == models[1].languages or len(models[1].languages) != 23:
        raise ValueError("language order changed")
    answers, truth = [{}, {}], {}
    stable = ("end_of_turn", "will_continue", "sentence_complete", "language_probability", "echo", "speaking_rate")
    diffs = {k: 0. for k in stable}
    for name, rows in groups.items():
        answers[0][name], answers[1][name], truth[name] = [], [], []
        for mic, ref, y in clips(name, rows):
            truth[name].append(y)
            a, b = [m.predict(mic, agent_audio=ref, agent_speaking=name.startswith(FLOOR) or name == "echo")
                    for m in models]
            if a.language != b.language:
                raise ValueError("language changed")
            for k in stable:
                diffs[k] = max(diffs[k], abs(getattr(a, k) - getattr(b, k)))
            answers[0][name].append(a)
            answers[1][name].append(b)
        print(name, len(rows), flush=True)
    report = dict(parent=measure(groups, answers[0], truth), candidate=measure(groups, answers[1], truth),
                  unchanged_max_abs=diffs, graphs=[sha(GRAPH), sha(path)],
                  windows=sum(map(len, groups.values())), sessions={k: len({r.get("session") for r in v}) for k, v in groups.items()},
                  inputs={n: dataset_key(rows, ROOT, paired=n.endswith("_mixed")) for n, rows in groups.items()})
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(diffs)
    if max(diffs.values()) > 1e-5:
        raise ValueError("unrelated head changed")


if __name__ == "__main__":
    main()
