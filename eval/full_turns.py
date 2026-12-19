"""Paired comparison on development-excluded validation conversations. No test manifests."""
import argparse
import json
import numpy as np
from cuewise import Cuewise, Policy
from eot_bench import standing
from model.full_records import HELD, OUT, FIT, GRAPH, turn_rows, guard, waveform, ROOT, sample
from model.integrity import sha, dataset_key, SplitGuard
from model.record_reads import GRAPHS, READS, select
from model.repeated import Replay, describe, paired, smart, timers
from model.metrics import binary_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", action="store_true")
    followup = parser.parse_args().followup
    target = OUT / ("followup.json" if followup else "turns.json")
    if target.exists():
        raise FileExistsError(target)
    path = OUT / "cuewise-full-v09.int8.onnx"
    if sha(path) != json.loads((OUT / "build.json").read_text())["sha256"]:
        raise ValueError("candidate changed")
    rows = turn_rows(HELD)
    policy = None
    if followup:
        previous = {r["id"] for r in rows}
        sessions = sorted({r["session"] for r in rows})
        available = select(ROOT / "manifests" / HELD / "val.jsonl")
        rows = [r for s in sessions for r in sample([v for v in available if v["session"] == s], 100)[50:]]
        if any(r["id"] in previous for r in rows):
            raise ValueError("repeated selection audio")
        policy = Policy(**json.loads((OUT / "timing.json").read_text())["policy"])
    guard(rows)
    SplitGuard(rows).check_rows(r for n in FIT for r in turn_rows(n))
    model = Cuewise.load(path, policy=policy, threads=2)
    reference = Cuewise.load(GRAPHS["smart"], threads=2)
    p = Cuewise.load(GRAPH).policy
    times = []
    scores = np.full((len(rows), len(READS), 5), np.nan)
    for i, row in enumerate(rows):
        at = 1500
        for j, ms in enumerate(READS):
            if row.get("pause_s") is not None and row["pause_s"] <= ms / 1000:
                break
            clip = waveform(row, ms)
            cue = model.predict(clip, silence_ms=ms)
            if not j:
                scores[i, 0, 4] = reference.predict(clip, silence_ms=ms).end_of_turn
            scores[i, j, :2] = [cue.end_of_turn, cue.will_continue]
            if at > ms:
                at = ms if cue.action == "end_turn" else cue.reply_after_ms
        times.append(at)
        if (i + 1) % 200 == 0:
            print(i + 1, "/", len(rows), flush=True)
    data = Replay(np.array([r["pause_s"] if r["pause_s"] is not None else np.inf for r in rows]),
                  np.array([r["end_of_turn"] for r in rows]), scores, np.array([r["session"] for r in rows]))
    def replay(policy):
        return timers(scores[:, :, 0], scores[:, :, 1], np.array([policy.threshold]), policy.silence_slope)[:, 0]
    np.testing.assert_array_equal(times, replay(model.policy))
    arms = {"smart": smart(data), "full_original_policy": replay(p), "full": np.array(times)}
    report = dict(n=len(rows), sessions=len(set(data.session)), data_key=dataset_key(rows, ROOT),
                  graphs={"full": sha(path), "smart": sha(GRAPHS["smart"])},
                  repeated={k: describe(data, v) for k, v in arms.items()},
                  paired=paired(data, arms["full"], arms["smart"]))
    for k, col in (("full", 0), ("smart", 4)):
        prediction = scores[:, 0, col]
        report[k] = {**binary_report(prediction, data.end),
                     **standing(prediction, np.where(np.isinf(data.pause), 0., data.pause), data.end)}
    report["continue"] = binary_report(scores[:, 0, 1], np.array([r["will_continue"] for r in rows], dtype=float))
    with target.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report)


if __name__ == "__main__":
    main()
