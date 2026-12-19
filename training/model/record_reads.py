"""Cache calibrated ONNX scores at the four engine reads. Validation audio only.

Run from the project root with PYTHONPATH=training:python. Audio stays on disk in
the original datasets. Store scores separately from every policy experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime
import soundfile as sf

from cuewise import Cuewise, runtime
from .integrity import SplitGuard, dataset_key, fingerprint, sha

READS = (200, 500, 800, 1200)
FIT = ("perit", "otospeech_task", "open_yap")
CHECK = "otospeech_280h_held"
RELEASE = Path("runs/release-v0.8")
GRAPHS = {
    "full": RELEASE / "cuewise-v0.8.int8.onnx",
    "fast": RELEASE / "cuewise-v0.8-fast.int8.onnx",
    "smart": Path.home() / ".cache/cuewise/smart-turn-v3.2.onnx",
}
PARENTS = {"full": Path("runs/hf-final/best.pt"), "fast": Path("runs/v0.8/fast.pt")}


def select(path: Path, per_session=None):
    with path.open() as f:
        rows = [r for r in map(json.loads, f) if r["event"] == "pause"
                and not (r.get("self_bc_like") or r.get("onset_in_overlap"))
                and (r.get("pause_s") is None or r["pause_s"] > READS[0] / 1000)]
    if not rows or any(r.get("split") != "val" or not isinstance(r["end_of_turn"], bool) for r in rows):
        raise ValueError(f"expected labelled validation pauses in {path}")
    if per_session:
        counts, kept = Counter(), []
        for r in sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest()):
            if counts[r["session"]] < per_session:
                kept.append(r)
                counts[r["session"]] += 1
        rows = kept
    return rows


def identity(rows, root):
    return {"graphs": {n: sha(p) for n, p in GRAPHS.items()}, "audio_rows": dataset_key(rows, root),
            "reader": sha(Path(__file__)), "extractor": sha(Path(runtime.compute_whisper_log_mel_features.__code__.co_filename)),
            "runtime": sha(Path(runtime.__file__)), "onnxruntime": onnxruntime.__version__,
            "numpy": np.__version__, "reads": list(READS)}


def score(rows, root, models, path, key):
    # scores[example, read, column] = full EOT, full continuation, fast EOT, fast continuation, Smart Turn
    scores = np.full((len(rows), len(READS), 5), np.nan, dtype=np.float32)
    offset = 0
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["key"].item() != key or saved["scores"].shape != scores.shape:
                raise ValueError(f"changed replay inputs, use a fresh output directory: {path}")
            scores[:] = saved["scores"]
            offset = int(saved["done"])
    silence = runtime.features(np.zeros(0, np.float32))
    began = time.monotonic()
    for i in range(offset, len(rows)):
        r = rows[i]
        source = next(root / r[k] for k in ("ihm_path", "ihm_source", "audio_path")
                      if r.get(k) and (root / r[k]).is_file())
        end = round(r["decision_time"] * 16000)
        first = max(0, end + READS[0] * 16 - runtime.WINDOW)
        with sf.SoundFile(source) as f:
            if f.samplerate != 16000 or f.channels != 1 or end > len(f):
                raise ValueError(f"invalid recording for {r['id']}")
            f.seek(first)
            audio = f.read(end + READS[-1] * 16 - first, dtype="float32")
        for j, ms in enumerate(READS):
            if r.get("pause_s") is not None and r["pause_s"] <= ms / 1000:
                break
            # Same features and batch size as runtime.predict, shared between the three graphs.
            stop = end + ms * 16 - first
            clip = audio[:stop]
            if len(clip) < stop:
                clip = np.pad(clip, (0, stop - len(clip)))
            x = runtime.features(clip)
            for col, name in ((0, "full"), (2, "fast"), (4, "smart")):
                if j and name == "smart":
                    continue
                model = models[name]
                feeds = {model._input: x}
                if model.hears_agent:
                    feeds[runtime.AGENT_INPUT] = silence
                names = None if name == "smart" else ["end_of_turn", "will_continue"]
                values = model._session.run(names, feeds)
                scores[i, j, col:col + len(values)] = [v.item() for v in values]
        if (i + 1) % 100 == 0 or i + 1 == len(rows):
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, key=key, scores=scores, done=i + 1)
            tmp.replace(path)
            print(path.stem, i + 1, "/", len(rows), round(time.monotonic() - began, 1), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    root = args.data_dir
    args.out.mkdir(parents=True, exist_ok=True)
    sets = {n: select(root / "manifests" / n / "val.jsonl", 50 if args.confirm else None)
            for n in ((CHECK,) if args.confirm else FIT)}
    guard = SplitGuard(r for rows in sets.values() for r in rows)
    for path in PARENTS.values():
        guard.checkpoint(path)
    models = {n: Cuewise.load(p, threads=1) for n, p in GRAPHS.items()}
    for name, rows in sets.items():
        info = identity(rows, root)
        key = fingerprint(info)
        path = args.out / f"{name}.npz"
        score(rows, root, models, path, key)
        info["cache_sha256"] = sha(path)
        (args.out / f"{name}.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
