"""Regression replay of the original 73 overlap events and 384 reaction windows."""
import json
from model.duplex_guard import FINAL
from model.full_records import FLOOR, records, sample, guard, ROOT
from model.full_skills import clips
from model.integrity import sha, dataset_key
from fresh_skills import instrument, evaluate


def main():
    dest = FINAL.parent / "overlap.json"
    if dest.exists() or sha(FINAL) != json.loads((dest.parent / "package.json").read_text())["sha256"]:
        raise ValueError("unexpected output or graph")
    model = instrument(FINAL)
    report = dict(candidate=sha(FINAL), code=sha(__file__), cases={}, inputs={})
    for name in FLOOR:
        pool = [r for r in records(name) if r["overlap_class"] in ("backchannel", "barge_in")]
        ordered = sample(pool,len(pool))
        def event(r):
            return (r["session"],r["speaker"],r["onset"])
        exclude = {event(r) for r in ordered[:448]}
        subsets = {"windows":ordered[256:448],"events":[r for r in pool if event(r) not in exclude]}
        guard(r for rows in subsets.values() for r in rows)
        for subset,rows in subsets.items():
            report["inputs"][name+"_"+subset] = dataset_key(rows,ROOT,paired=True)
            for suffix in ("","_mixed"):
                for r,(mic,ref,y) in zip(rows,clips(name+suffix,rows)):
                    if subset == "events" and r["reaction_s"] != .5:
                        continue
                    out = report["cases"].setdefault(subset + suffix, dict(barge=0,ack=0,caught=[0,0],stops=[0,0]))
                    out["barge" if y else "ack"] += 1
                    for j,(p,e) in enumerate(evaluate(model,mic,ref)):
                        out["caught" if y else "stops"][j] += int(p >= .5 and not (e and ref is not None and ref.any()))
    mixed = report["cases"]["events_mixed"]
    if (mixed["caught"][0],mixed["barge"],mixed["stops"][0],mixed["ack"]) != (19,28,2,45):
        raise ValueError("failed to reproduce legacy settings")
    with dest.open("x") as f:
        json.dump(report,f,indent=2)
    print(report["cases"])


if __name__ == "__main__":
    main()
