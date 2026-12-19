"""Test compatible outside classifiers on the same frozen Full encoder. No third-party code."""
from pathlib import Path
import json

from .full_fit import FIT, SMART, SMART_TURN_FP32, OUT, apply, smart_turn_tensors, turn_rows, unpack, sha, auroc, logit
from .outside import state

LOCAL = Path.home() / ".cache/cuewise/outside"
SOURCES = ("matthiastl/smart-turn-telephony", "pikaia-ai/smart-turn-v3.2-interview", "adimyth/indic-smart-turn",
           "pipecat-ai/backchannel-detector", "pipecat-ai/voice-reader")


def main():
    if sha(SMART) != SMART_TURN_FP32["sha256"]:
        raise ValueError("source mismatch")
    base = smart_turn_tensors(SMART)
    rows = {n: turn_rows(n) for n in FIT}
    data = {n: unpack(OUT / f"{n}.npz", r) for n, r in rows.items()}
    report = {}
    for source in map(json.loads, (LOCAL / "sources.jsonl").read_text().splitlines()):
        repo = source["repo"]
        if repo not in SOURCES:
            continue
        path = LOCAL / repo.replace("/", "_") / Path(source["file"]).name
        info = report[repo] = dict(revision=source["revision"], sha256=sha(path))
        try:
            weights, gap = state(path, base)
        except ValueError as exc:
            info["incompatible"] = str(exc)
            continue
        classifier = {k.removeprefix("classifier."): v for k, v in weights.items() if k.startswith("classifier.")}
        info.update(matched=len(base), distance=gap)
        for n in FIT:
            truth = [r["end_of_turn"] for r in rows[n]]
            native = logit(data[n]["end_of_turn"])
            outside = apply(classifier, data[n], 1)[:, 0] / 1.741101126592248
            info[n] = {str(a): auroc((1-a)*native + a*outside, truth) for a in (0., .25, .5, 1.)}
    with (OUT / "donors.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
