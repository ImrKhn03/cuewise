"""Record every output of one Full graph at the four engine reads on the development calls, then report its turn timing.

    PYTHONPATH=training:python .venv-train/bin/python -m model.parent_reads --out runs/delay-plan/reads
    PYTHONPATH=training:python .venv-train/bin/python -m model.parent_reads --out runs/delay-plan/reads --report

Validation audio of the development sets only. The windows follow `model.record_reads`, whose file stays unchanged
because its hash keys older caches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime
import soundfile as sf

from cuewise import Cuewise, runtime
from .integrity import dataset_key, fingerprint, sha
from .record_reads import FIT, GRAPHS, READS, select
from .repeated import Replay, describe, timers

PARENT = Path("runs/full-v098/paired-development/cuewise-full.onnx")
PREVIOUS = Path("runs/repeated-v08")
SCALARS = ("end_of_turn", "will_continue", "backchannel", "barge_in", "phone_line", "noise", "speaking_rate",
           "sentence_complete", "echo", "voice_activity")
COLUMNS = (*SCALARS, "language_top", "language_top_score", "smart_turn")


def clips(row, root):
    """(read in ms, the caller's own track up to that read) for each read before the caller speaks again."""
    root = Path(root)
    source = next(root / row[k] for k in ("ihm_path", "ihm_source", "audio_path")
                  if row.get(k) and (root / row[k]).is_file())
    end = round(row["decision_time"] * 16000)
    first = max(0, end + READS[0] * 16 - runtime.WINDOW)
    with sf.SoundFile(source) as f:
        if f.samplerate != 16000 or f.channels != 1 or end > len(f):
            raise ValueError(f"invalid recording for {row['id']}")
        f.seek(first)
        audio = f.read(end + READS[-1] * 16 - first, dtype="float32")
    for ms in READS:
        if row.get("pause_s") is not None and row["pause_s"] <= ms / 1000:
            return
        stop = end + ms * 16 - first
        clip = audio[:stop]
        yield ms, np.pad(clip, (0, stop - len(clip)))


def record(rows, root, parent: Cuewise, smart: Cuewise) -> np.ndarray:
    values = np.full((len(rows), len(READS), len(COLUMNS)), np.nan, dtype=np.float32)
    for i, row in enumerate(rows):
        for j, (_, clip) in enumerate(clips(row, root)):
            out = parent._run(clip, None)
            language = np.asarray(out["language"]).reshape(-1)
            values[i, j, :len(SCALARS)] = [np.asarray(out[name]).reshape(-1)[0] for name in SCALARS]
            values[i, j, len(SCALARS):len(SCALARS) + 2] = language.argmax(), language.max()
            if not j:
                values[i, 0, -1] = smart.probabilities(clip)["end_of_turn"]
        if (i + 1) % 200 == 0 or i + 1 == len(rows):
            print(i + 1, "/", len(rows), flush=True)
    return values


def identity(rows, root, parent: Path) -> dict:
    return {"parent": sha(parent), "smart": sha(GRAPHS["smart"]), "audio_rows": dataset_key(rows, root),
            "reader": sha(Path(__file__)), "runtime": sha(Path(runtime.__file__)),
            "extractor": sha(Path(runtime.compute_whisper_log_mel_features.__code__.co_filename)),
            "onnxruntime": onnxruntime.__version__, "numpy": np.__version__, "reads": list(READS),
            "columns": list(COLUMNS)}


def saved(out: Path, name: str, rows, root, parent: Path) -> np.ndarray:
    path = out / f"{name}.npz"
    info = json.loads(path.with_suffix(".json").read_text())
    if info.pop("cache_sha256") != sha(path) or info != identity(rows, root, parent):
        raise ValueError(f"stale reads for {name}: record them again into a new folder")
    with np.load(path, allow_pickle=False) as data:
        return data["values"].astype(float)


def previous(name: str, rows, root) -> np.ndarray:
    path = PREVIOUS / f"{name}.npz"
    info = json.loads(path.with_suffix(".json").read_text())
    if info["cache_sha256"] != sha(path) or info["audio_rows"] != dataset_key(rows, root):
        raise ValueError(f"the 13 December reads do not cover the same rows of {name}")
    with np.load(path, allow_pickle=False) as data:
        return data["scores"].astype(float)


def agreement(new: np.ndarray, old: np.ndarray) -> dict:
    both = np.isfinite(new) & np.isfinite(old)
    return {"same_reads": bool(np.array_equal(np.isfinite(new), np.isfinite(old))), "values": int(both.sum()),
            "identical": int((new[both] == old[both]).sum()), "max_abs_diff": float(np.abs(new - old)[both].max())}


def turn_table(values: np.ndarray, rows, policy) -> dict:
    data = Replay(np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in rows]),
                  np.array([r["end_of_turn"] for r in rows]), values, np.array([r["session"] for r in rows]))
    parent = timers(values[:, :, 0], values[:, :, 1], np.array([policy.threshold]), policy.silence_slope)[:, 0]
    smart = np.where(values[:, 0, -1] > .5, 200., 1500.)
    return {"parent": describe(data, parent), "smart_turn_one_read": describe(data, smart)}


def report(out: Path, root: Path, parent: Path) -> dict:
    policy = Cuewise.load(parent).policy
    result = {"parent": str(parent), "parent_sha256": sha(parent),
              "policy": {"threshold": policy.threshold, "slope": policy.silence_slope,
                         "hold_threshold": policy.hold_threshold, "max_hold_ms": policy.max_hold_ms,
                         "timeout_ms": policy.timeout_ms}}
    for name in FIT:
        rows = select(root / "manifests" / name / "val.jsonl")
        values, old = saved(out, name, rows, root, parent), previous(name, rows, root)
        result[name] = {"pauses": len(rows), **turn_table(values, rows, policy),
                        "versus_13_december": {"end_of_turn": agreement(values[:, :, 0], old[:, :, 0]),
                                               "will_continue": agreement(values[:, :, 1], old[:, :, 1]),
                                               "smart_turn": agreement(values[:, :1, -1], old[:, :1, 4])}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        result = report(args.out, args.data_dir, args.parent)
        (args.out / "parent-turns.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    parent, smart = Cuewise.load(args.parent, threads=1), Cuewise.load(GRAPHS["smart"], threads=1)
    for name in FIT:
        rows = select(args.data_dir / "manifests" / name / "val.jsonl")
        info = identity(rows, args.data_dir, args.parent)
        path = args.out / f"{name}.npz"
        if path.exists():
            raise FileExistsError(f"{path}: record into a new folder")
        print(name, len(rows), "pauses", flush=True)
        np.savez(path, key=fingerprint(info), values=record(rows, args.data_dir, parent, smart))
        info["cache_sha256"] = sha(path)
        path.with_suffix(".json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
