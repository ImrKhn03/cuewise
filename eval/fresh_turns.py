"""Run the frozen turn policy on previously unused speaker IDs. No training calls."""
import json
import numpy as np

from cuewise import Cuewise
from model.fresh_calls import FRESH, WORK, SILERO
from model.full_records import ROOT, OUT, HELD, records, guard, waveform, sample
from model.integrity import sha, dataset_key
from model.record_reads import GRAPHS, READS, select
from model.repeated import describe, paired, timers
from confirm_timers import replay, summary


def checked():
    meta = json.loads((WORK / "extended.json").read_text())
    first = json.loads((WORK / "fresh.json").read_text())
    path = FRESH / "extended.jsonl"
    if (meta["manifest"] != sha(path) or first["manifest"] != meta["prior_manifest"]
            or first["manifest"] != sha(FRESH / "val.jsonl") or first["vad"] != sha(SILERO)
            or first["plan"] != sha(WORK / "plan.json") or meta["plan"] != sha(WORK / "extension.json")):
        raise ValueError("unverified validation data")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    participants = {(r["session"], r["speaker_global"]) for r in rows}
    if (len(participants) != meta["speakers"] or len({x[1] for x in participants}) != len(participants)
            or any(r["split"] != "val" for r in rows)):
        raise ValueError("speaker reused")
    check = guard(rows)
    check.check_rows(records(HELD))
    if any(r["speaker_global"] in {x[1] for x in participants} for n in ("otospeech_task",)
           for split in ("train", "val") for r in records(n, split)):
        raise ValueError("task speaker reused")
    return rows


def comparison(rows, a, b):
    d = replay(rows)
    report = summary(d, {"smart": describe(d, b), "full": describe(d, a)})
    arms = {"smart": b, "fixed_800": np.full(len(rows), 800), "matched_full": np.full(len(rows), report["matched_full"]["wait_ms"])}
    return dict(n=len(rows), sessions=len(set(d.session)), scores=report,
                intervals={n: paired(d, a, at) for n,at in arms.items()},
                primary_pass=all(report["full"]["cuts"] < report[n]["cuts"] and
                                 report["full"]["mean_ms"] <= report[n]["mean_ms"] for n in ("smart","fixed_800")))


def run(rows, full, smart):
    scores = np.full((len(rows), len(READS), 2), np.nan)
    a, b = [], []
    for i, row in enumerate(rows):
        at = 1500
        for j, ms in enumerate(READS):
            if ms >= at or (row["pause_s"] is not None and ms/1000 >= row["pause_s"]):
                break
            x = waveform(row, ms)
            if j == 0:
                b.append(200 if smart.predict(x, silence_ms=ms).end_of_turn > .5 else 1500)
            cue = full.predict(x, silence_ms=ms)
            scores[i,j] = [cue.end_of_turn, cue.will_continue]
            at = ms if cue.action == "end_turn" else cue.reply_after_ms
        a.append(at)
        if (i + 1) % 50 == 0:
            print("pauses", i+1, "/", len(rows), flush=True)
    np.testing.assert_array_equal(a, timers(scores[:,:,0], scores[:,:,1], np.array([.81]),3.)[:,0])
    return np.array(a), np.array(b)


def main():
    destination = WORK / "fresh-turns.json"
    if destination.exists():
        raise FileExistsError(destination)
    checked()
    original = select(FRESH / "val.jsonl")
    pool = select(FRESH / "extended.jsonl")
    rows = [r for s in sorted({r["session"] for r in pool})
            for r in sample([v for v in pool if v["session"] == s],50)]
    first = np.array([r["session"] in {v["session"] for v in original} for r in rows])
    source = OUT / "voice/cuewise-full.onnx"
    if (sha(source) != json.loads((WORK / "plan.json").read_text())["source"]
            or sha(GRAPHS["smart"]) != json.loads((OUT / "followup.json").read_text())["graphs"]["smart"]):
        raise ValueError("unexpected graph")
    # This comparison uses the unchanged v0.9.1 turn branch, independently of all duplex fitting.
    full, smart = [Cuewise.load(p,threads=1) for p in (source, GRAPHS["smart"])]
    a, b = run(rows,full,smart)
    result = dict(pooled=comparison(rows,a,b), cohort_one=comparison(
        [r for flag,r in zip(first,rows) if flag], a[first], b[first]),
        code=sha(__file__), inputs=dataset_key(rows, ROOT), graphs=[sha(source),sha(GRAPHS["smart"])],
        policy=vars(full.policy), speakers=len({r["speaker_global"] for r in rows}))
    with destination.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(result["pooled"])


if __name__ == "__main__":
    main()
