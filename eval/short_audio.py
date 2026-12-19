"""Paired short-window and interruption validation for the frozen Full update."""
import argparse
import json
import numpy as np

from cuewise import Cuewise, Policy
from model.augment import noise
from model.data import PauseDataset
from model.full_records import ROOT, FLOOR, records, guard, sample
from model.full_skills import clips, probe_rows
from model.short_build import DEST, SOURCE, WORK, BARGE
from model.integrity import sha, dataset_key


def groups():
    selected = probe_rows()
    data = {}
    for name in (*FLOOR, "echo"):
        skip = {r["id"] for r in selected[name]}
        pool = [r for r in records(name) if r["id"] not in skip]
        if name == "echo":
            data[name] = sample(pool, 896)[384:]
            continue
        pool = [r for r in pool if r["overlap_class"] in ("backchannel", "barge_in")]
        # Each event has four reaction times. Exclude every onset seen in either earlier pass.
        def event(r):
            return r["session"], r["speaker"], r["onset"]
        exclude = {event(r) for r in selected[name] + sample(pool, 192)}
        data[name] = [r for r in pool if event(r) not in exclude]
        if len(data[name]) != 4 * len(set(map(event, data[name]))):
            raise ValueError("incomplete reaction sequence")
    pool = [r for r in records("otospeech_280h_silence") if r["event"] == "pause"]
    data["noise"] = [r for s in sorted({r["session"] for r in pool})
                     for r in sample([r for r in pool if r["session"] == s], 2)]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    pilot = parser.parse_args().pilot
    path = WORK / DEST.name if pilot else DEST
    cut = .425 if pilot else BARGE
    output = path.parent / "validation.json"
    if output.exists():
        raise FileExistsError(output)
    info = json.loads((path.parent / "package.json").read_text())
    if sha(path) != info["sha256"] or sha(SOURCE) != info["parent_sha256"]:
        raise ValueError("unexpected graph")
    rows = groups()
    if not pilot:
        # Additional untouched row IDs. Sessions may recur in the earlier checks.
        exclude = {r["id"] for r in probe_rows()["echo"]}
        pool = [r for r in records("echo") if r["id"] not in exclude]
        rows["echo_extra"] = sample(pool, 1536)[896:]
    guard(r for items in rows.values() for r in items)
    models = [Cuewise.load(p, policy=Policy(barge_in_threshold=t), threads=4)
              for p, t in [(SOURCE, .5), (path, cut)]]
    report = dict(graphs=[sha(p) for p in (SOURCE, path)], thresholds=[.5, cut], code=sha(__file__),
                  inputs={n: dataset_key(group, ROOT, paired=n in FLOOR) for n, group in rows.items()},
                  sessions={n: len({r["session"] for r in group}) for n, group in rows.items()})
    unchanged = ("end_of_turn", "will_continue", "barge_in", "backchannel", "sentence_complete",
                 "phone_line", "speaking_rate", "language_probability")
    diffs = dict.fromkeys(unchanged, 0.)
    report["pairs"] = 0

    def predict(mic, ref=None):
        a, b = [m.predict(mic, agent_audio=ref, agent_speaking=ref is not None) for m in models]
        for k in unchanged:
            diffs[k] = max(diffs[k], abs(getattr(a, k) - getattr(b, k)))
        if a.language != b.language or max(diffs.values()) > 1e-5:
            raise ValueError("unrelated output changed")
        report["pairs"] += 1
        return a, b

    dataset = PauseDataset.__new__(PauseDataset)
    dataset.data_dir = ROOT
    for seconds in (1, 3, 8):
        counts = report[f"noise_{seconds}s"] = dict(n=0, clean_flags=[0, 0], noisy_flags=[0, 0])
        for i, row in enumerate(rows["noise"]):
            rng = np.random.default_rng([801, i, seconds])
            x = dataset.audio(row)[-seconds * 16000:]
            if np.max(np.abs(x)) < .002:
                continue
            counts["n"] += 1
            for k, y in (("clean_flags", x), ("noisy_flags", noise(x, rng, (0., 15.)))):
                for j, cue in enumerate(predict(y)):
                    counts[k][j] += int(cue.noise >= .5)
        print(seconds, counts, flush=True)
    for key in ("echo",) if pilot else ("echo", "echo_extra"):
        echo = report[key] = {}
        for row, (mic, ref, label) in zip(rows[key], clips("echo", rows[key])):
            category = "positive" if label else row["kind"]
            counts = echo.setdefault(category, dict(n=0, flags=[0, 0]))
            counts["n"] += 1
            for j, cue in enumerate(predict(mic, ref)):
                counts["flags"][j] += int(cue.echo >= .5)
        print(key, echo, flush=True)
    for suffix in ("", "_mixed"):
        results = report["floor" + suffix] = {}
        for name in FLOOR:
            for r, (mic, ref, label) in zip(rows[name], clips(name + suffix, rows[name])):
                # No echo veto without a real playback signal, just like the Node client.
                a, b = predict(mic, ref)
                counts = results.setdefault(str(r["reaction_s"]), dict(barge=0, ack=0, caught=[0, 0], stops=[0, 0]))
                counts["barge" if label else "ack"] += 1
                for j, cue in enumerate((a, b)):
                    valid = ref is not None and np.any(ref)
                    allowed = not valid or cue.echo < .5
                    counts["caught" if label else "stops"][j] += int(allowed and cue.barge_in >= report["thresholds"][j])
        print(suffix, results, flush=True)
    report["max_abs_change"] = diffs
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
