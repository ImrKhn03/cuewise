"""Interleave two exported pause graphs on all four call validation manifests."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from cuewise import Cuewise
from eot_bench import standing
from model.integrity import sha, SplitGuard

CALLS = ("perit_silence", "otospeech_task_silence", "open_yap_silence", "otospeech_280h_silence")


def run(folder, root, reference, limit):
    output = folder / ("screen.json" if limit else "all-calls.json")
    if output.exists():
        raise FileExistsError(output)
    files = {"reference": reference, "narrow": folder / "pause.int8.onnx"}
    models = {n: Cuewise.load(path, threads=1) for n, path in files.items()}
    if models["narrow"].policy != models["reference"].policy:
        raise ValueError("different policies")
    manifests = {n: root / "manifests" / n / "val.jsonl" for n in CALLS}
    sets = {}
    for name, path in manifests.items():
        with path.open() as f:
            rows = [r for r in map(json.loads, f) if r["event"] == "pause" and r.get("end_of_turn") in (True, False)]
        rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).digest())
        sets[name] = rows[:limit]
    SplitGuard(r for rows in sets.values() for r in rows).checkpoint(folder / "narrow.pt")
    answers, totals = {}, []
    for name, rows in sets.items():
        records = []
        for i, row in enumerate([rows[0]] * 3 + rows, -3):
            source = next(root / row[k] for k in ("ihm_path", "ihm_source", "audio_path")
                          if row.get(k) and (root / row[k]).is_file())
            with sf.SoundFile(source) as f:
                if f.samplerate != 16000 or f.channels != 1:
                    raise ValueError("expected mono 16 kHz")
                f.seek(max(0, round(row["audio_start"] * 16000)))
                audio = f.read(round(row["audio_end"] * 16000) - f.tell(), dtype="float32")
            scores = {}
            for key in list(models)[::1 if i % 2 else -1]:
                start = time.perf_counter()
                cue = models[key].predict(audio, silence_ms=row.get("silence_s", .2) * 1000)
                scores[key] = ((time.perf_counter() - start) * 1000, cue.end_of_turn, cue.action, cue.reply_after_ms)
            if i >= 0:
                records.append((row["end_of_turn"], row.get("pause_s") or 0., scores))
        totals.extend(records)
        answers[name] = summarize(records)
        print(name, answers[name], flush=True)
    answers["pooled"] = summarize(totals)
    print("pooled", answers["pooled"], flush=True)
    with output.open("x") as f:
        json.dump(dict(scores=answers, sha256={n: sha(path) for n, path in {**files, **manifests}.items()}),
                  f, indent=2, allow_nan=False)


def summarize(records):
    ends, durations, scores = zip(*records)
    out = dict(n=len(scores), changes=sum(s["narrow"][2:] != s["reference"][2:] for s in scores))
    for name in ("reference", "narrow"):
        ms, probabilities, actions, _ = zip(*(s[name] for s in scores))
        metrics = standing(np.array(probabilities), np.array(durations), np.array(ends))
        out[name] = dict(p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                         early_cuts=int(np.sum((np.array(actions) == "end_turn") & ~np.array(ends))),
                         immediate_ends=int(np.sum((np.array(actions) == "end_turn") & np.array(ends))), **metrics)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", default=Path("training/data"), type=Path)
    parser.add_argument("--reference", default=Path("runs/endpoint-v08/cuewise-pause.int8.onnx"), type=Path)
    parser.add_argument("--limit", type=int)
    run(**vars(parser.parse_args()))
