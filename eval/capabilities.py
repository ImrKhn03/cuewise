"""Check exported predictions on explicitly labelled validation recordings.

Rows use 16 kHz mono WAV/FLAC paths and absolute start/end seconds, plus a labels
object with the names used by Cue. Echo requires a synchronized agent track and
a recorded echo label. No generated mixtures or implicit test fallback.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from cuewise import Cuewise
from cuewise.models import sha256

BINARY = {"end_of_turn", "will_continue", "barge_in", "backchannel", "echo",
          "noise", "phone_line", "sentence_complete", "request_stable"}


def audio(path, start, end):
    with sf.SoundFile(path) as f:
        if f.samplerate != 16000 or f.channels != 1 or not 0 <= start < end <= f.frames:
            raise ValueError("need synchronized mono 16 kHz recordings covering the window")
        f.seek(start)
        return f.read(end - start, dtype="float32")


def evaluate(model, records, root):
    results = defaultdict(list)
    sessions = defaultdict(set)
    for r in records:
        if r.get("split") != "val" or r.get("synthetic") is not False:
            raise ValueError("expected explicitly marked real validation recordings")
        labels = r["labels"]
        if not labels or set(labels) - BINARY - {"language", "speaking_rate"}:
            raise ValueError("unknown or missing labels")
        if "echo" in labels and not r.get("agent_path"):
            raise ValueError("echo validation needs recorded reference audio")
        end = round(r["audio_end"] * 16000)
        start = max(0, end - 128000, round(r["audio_start"] * 16000))
        reference = audio(root / r["agent_path"], start, end) if r.get("agent_path") else None
        cue = model.predict(audio(root / r["audio_path"], start, end), agent_audio=reference,
                            agent_speaking=r.get("agent_speaking", False), silence_ms=r.get("silence_ms", 0))
        for name, truth in labels.items():
            value = getattr(cue, name)
            if value is None:
                raise ValueError(f"model has no {name} output")
            if name == "language":
                key, score = f"language.{truth}.recall", float(value == truth)
            elif name == "speaking_rate":
                key, score = "speaking_rate.mae", abs(value - float(truth))
            else:
                if not isinstance(truth, bool):
                    raise ValueError(f"{name} needs true or false")
                threshold = {"barge_in": model.policy.barge_in_threshold, "echo": model.policy.echo_threshold,
                             "end_of_turn": model.policy.threshold, "will_continue": model.policy.hold_threshold}.get(name, .5)
                key = name + (".recall" if truth else ".false_positive_rate")
                score = float(value >= threshold)
            results[key].append(score)
            sessions[key].add(r["session"])
    if not results:
        raise ValueError("empty validation data")
    return {key: {"value": float(np.mean(scores)), "n": len(scores), "sessions": len(sessions[key])}
            for key, scores in results.items()}


def failures(metrics, requirements):
    failed = []
    for key, limits in requirements.items():
        if not limits or set(limits) - {"min", "max", "sessions", "n"}:
            raise ValueError(f"invalid limits for {key}")
        m = metrics.get(key)
        if (not m or not np.isfinite(m["value"]) or m["sessions"] < limits.get("sessions", 1)
                or m["n"] < limits.get("n", 1) or not limits.get("min", -np.inf) <= m["value"] <= limits.get("max", np.inf)):
            failed.append(key)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--requirements", type=Path, required=True)
    args = parser.parse_args()
    with args.manifest.open() as f:
        scores = evaluate(Cuewise.load(args.model), (json.loads(line) for line in f if line.strip()), args.data_dir)
    rejected = failures(scores, json.loads(args.requirements.read_text()))
    print(json.dumps({"model_sha256": sha256(args.model), "manifest_sha256": sha256(args.manifest),
                      "metrics": scores, "failed": rejected}, indent=2))
    raise SystemExit(int(bool(rejected)))
