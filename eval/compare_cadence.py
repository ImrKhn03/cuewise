"""Secondary check. Give Smart Turn the same read opportunities as the packaged Full model."""
import json
import numpy as np

from cuewise import Cuewise, runtime
from fresh_turns import checked, WORK, FRESH, sample, select, ROOT, waveform, GRAPHS, READS
from confirm_timers import replay
from model.repeated import describe, paired
from model.duplex_guard import FINAL
from model.integrity import dataset_key, sha


def main():
    dest = FINAL.parent / "cadence.json"
    if dest.exists():
        raise FileExistsError(dest)
    checked()
    study = json.loads((WORK / "fresh-turns.json").read_text())
    info = json.loads((dest.parent / "package.json").read_text())
    if (sha(FINAL) != info["sha256"] or info["parent"] != study["graphs"][0]
            or sha(GRAPHS["smart"]) != study["graphs"][1]):
        raise ValueError("changed model")
    pool = select(FRESH / "extended.jsonl")
    rows = [r for s in sorted({r["session"] for r in pool})
            for r in sample([v for v in pool if v["session"] == s], 50)]
    if dataset_key(rows, ROOT) != study["inputs"]:
        raise ValueError("changed audio")
    data = replay(rows)
    full, smart = [Cuewise.load(p, threads=2) for p in (FINAL, GRAPHS["smart"])]
    deadlines = np.full((3, len(rows)), 1500.)
    counts = [0, 0]
    for i, row in enumerate(rows):
        for ms in READS:
            if data.pause[i] <= ms / 1000 or ms >= max(deadlines[0, i], deadlines[2, i]):
                break
            x = waveform(row, ms)
            if ms < deadlines[0, i]:
                cue = full.predict(x, silence_ms=ms)
                deadlines[0, i] = ms if cue.action == "end_turn" else cue.reply_after_ms
                counts[0] += 1
            if ms < deadlines[2, i]:
                counts[1] += 1
                if smart.predict(x, silence_ms=ms).end_of_turn > .5:
                    deadlines[2, i] = ms
                    if ms == READS[0]:
                        deadlines[1, i] = ms
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    scores = {k: describe(data, v) for k, v in zip(("full", "smart", "smart_repeat"), deadlines)}
    if any(scores[k] != study["pooled"]["scores"][k] for k in ("full", "smart")):
        raise ValueError("packaged graph or baseline did not reproduce original replay")
    report = dict(candidate=sha(FINAL), smart=sha(GRAPHS["smart"]), inputs=study["inputs"],
                  code=sha(__file__), runtime=sha(runtime.__file__), reads=list(READS), scores=scores,
                  predictions=dict(full=counts[0], smart=len(rows), smart_repeat=counts[1]),
                  paired_vs_repeat=paired(data, deadlines[0], deadlines[2]))
    with dest.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report)


if __name__ == "__main__":
    main()
