"""Compare edited graphs with their parents on validation audio at batch size one."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from cuewise import Cuewise, runtime
from .record_reads import select
from .integrity import sha


def check(path, count, root):
    report = json.loads(path.with_suffix(".json").read_text())
    source = Path(report["source"])
    if sha(source) != report["parent_sha256"] or sha(path) != report["sha256"]:
        raise ValueError("graph changed")
    graphs = [Cuewise.load(p, threads=1) for p in (source, path)]
    rows = select(root / "manifests/perit/val.jsonl")
    deltas, errors, changes = [], [], 0
    timings = [[], []]
    for i in range(count):
        row = rows[i * len(rows) // count]
        end = round(row["decision_time"] * 16000) + 3200
        audio = next(root / row[k] for k in ("ihm_path", "ihm_source", "audio_path")
                     if row.get(k) and (root / row[k]).is_file())
        clip, rate = sf.read(audio, start=max(0, end - runtime.WINDOW), stop=end, dtype="float32")
        if rate != 16000 or clip.ndim != 1:
            raise ValueError("expected 16 kHz mono")
        results = [None, None]
        for j in (i % 2, 1 - i % 2):
            cue = results[j] = graphs[j].predict(clip, silence_ms=200)
            if i >= 2:
                timings[j].append(cue.inference_ms)
        a, b = results
        for key in set(a.as_dict()) - {"end_of_turn", "model", "action", "inference_ms", "reply_after_ms"}:
            if getattr(a, key) != getattr(b, key):
                raise ValueError(f"{key} changed")
        p, q = a.end_of_turn, a.will_continue
        if 0 < p < 1 and 0 < q < 1:
            expected = 1 / (1 + (1 - p) / p * (q / (1 - q)) ** report["alpha"])
            errors.append(abs(b.end_of_turn - expected))
        deltas.append(abs(b.end_of_turn - p))
        changes += a.action != b.action
    if max(errors) > .0001 or max(deltas) == 0:
        raise ValueError(f"unexpected score difference {max(errors)}")
    return dict(sha256=sha(path), samples=count, unsaturated=len(errors), max_error=max(errors),
                mean_abs_change=float(np.mean(deltas)), changed_actions=changes,
                p50_ms=[float(np.median(t)) for t in timings], p95_ms=[float(np.percentile(t, 95)) for t in timings])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--root", type=Path, default=Path("training/data"))
    args = parser.parse_args()
    data = check(**vars(args))
    print(data)
    args.path.with_suffix(".verify.json").write_text(json.dumps(data, indent=2))
