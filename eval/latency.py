"""Interleave CPU measurements on the same validation pauses. Include feature extraction and policy."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from cuewise import Cuewise


def measure(paths, manifest, data_dir, count, reference=None, threads=1):
    if count < 1:
        raise ValueError("count must be positive")
    models = {name: Cuewise.load(path, threads=threads) for name, path in paths.items()}
    timings = {k: [] for k in paths}
    errors = {k: 0. for k in paths}
    flips = {k: 0 for k in paths}
    actions = {k: [] for k in paths}
    ends = []
    with manifest.open() as f:
        clips = [r for r in map(json.loads, f) if r["event"] == "pause" and r.get("audio_row") is None]
    clips.sort(key=lambda r: hashlib.sha256(str(r["id"]).encode()).digest())
    if not clips:
        raise ValueError("need validation pauses with 16 kHz WAV/FLAC audio")
    for i, row in enumerate([clips[0]] * 3 + clips[:count], -3):
        with sf.SoundFile(data_dir / (row.get("ihm_path") or row["audio_path"])) as f:
            if f.samplerate != 16000 or f.channels != 1:
                raise ValueError("expected mono 16 kHz")
            f.seek(max(0, round(row["audio_start"] * 16000)))
            audio = f.read(round(row["audio_end"] * 16000) - f.tell(), dtype="float32")
        if i >= 0:
            ends.append(bool(row["end_of_turn"]))
        order = list(paths)
        start = i % len(order)
        cues = {}
        for name in order[start:] + order[:start]:
            began = time.perf_counter_ns()
            cues[name] = models[name].predict(audio, silence_ms=row.get("silence_s", 0.2) * 1000)
            if i >= 0:
                actions[name].append(cues[name].action == "end_turn")
                timings[name].append((time.perf_counter_ns() - began) / 1e6)
        if reference and i >= 0:
            for name, cue in cues.items():
                if cue.will_continue is None:
                    continue
                ref = cues[reference]
                flips[name] += (cue.action, cue.reply_after_ms) != (ref.action, ref.reply_after_ms)
                errors[name] = max(errors[name], abs(cue.end_of_turn - ref.end_of_turn), abs(cue.will_continue - ref.will_continue))
    ends = np.asarray(ends)
    return {name: {"n": len(t), "holds": int((~ends).sum()), "turn_ends": int(ends.sum()),
                   "early_cut_ins": int(np.sum(np.asarray(actions[name]) & ~ends)),
                   "immediate_correct_replies": int(np.sum(np.asarray(actions[name]) & ends)), "p50_ms": round(float(np.median(t)), 3),
                   "p95_ms": round(float(np.percentile(t, 95)), 3),
                   **({"max_pause_error": errors[name], "decision_changes": flips[name]}
                      if reference and cues[name].will_continue is not None else {})} for name, t in timings.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="name=path")
    parser.add_argument("--reference", help="name of equivalent full Cuewise model for parity checks")
    parser.add_argument("--manifest", type=Path, default=Path("training/data/manifests/perit_silence/val.jsonl"))
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(measure(dict(s.split("=", 1) for s in args.model), args.manifest, args.data_dir,
                             args.count, args.reference, args.threads), indent=2))
