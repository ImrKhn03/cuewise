"""Extract the shipped eight-second INT8 model's pooled features on local audio."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf

from cuewise import runtime
from .integrity import SplitGuard, dataset_key, sha, fingerprint
from .record_reads import FIT, CHECK, GRAPHS, PARENTS, select

ROOT = Path("training/data")
OUT = Path("runs/full-v09")
GRAPH = GRAPHS["full"]
HELD = "otospeech_280h"
FLOOR = ("floor_dense", "open_yap_floor")
OUTPUTS = ["end_of_turn", "will_continue", "sentence_complete", "barge_in", "backchannel",
           "phone_line", "noise", "speaking_rate", "echo", "language", "/ReduceSum_output_0"]


def records(name, split="val"):
    with (ROOT / "manifests" / name / f"{split}.jsonl").open() as file:
        return [json.loads(line) for line in file if line.strip()]


def sample(rows, n):
    return sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest())[:n]


def turn_rows(name):
    if name == "train":
        rows = []
        for d in (*FIT, HELD):
            allowed = [r for r in records(d, "train") if r["event"] == "pause"
                       and not r.get("self_bc_like") and not r.get("onset_in_overlap")
                       and (r.get("pause_s") is None or r["pause_s"] > .2)]
            rows.extend(sample(allowed, 600))
        if any(r["split"] != "train" for r in rows):
            raise ValueError("expected training data")
        return rows
    rows = select(ROOT / "manifests" / name / "val.jsonl")
    if name == HELD:
        previous = records(CHECK)
        exclude = {r["session"] for r in previous}
        rows = [r for r in rows if r["session"] not in exclude]
        SplitGuard(rows).check_rows(previous)
        rows = [r for s in sorted({r["session"] for r in rows})
                for r in sample([r for r in rows if r["session"] == s], 50)]
    return rows


def guard(rows):
    check = SplitGuard(rows)
    check.checkpoint(PARENTS["full"])
    check.check([ROOT / "manifests" / d / "train.jsonl" for d in
                 (*FIT, HELD, *FLOOR, "echo", "open_yap_rate")])
    return check


def session(path=GRAPH, threads=2):
    model = onnx.load(path)
    model.graph.output.append(onnx.helper.make_tensor_value_info(OUTPUTS[-1], onnx.TensorProto.FLOAT, [None, 384]))
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), opt, providers=["CPUExecutionProvider"])


def waveform(row, delay=200):
    end = round(row["decision_time"] * 16000) + delay * 16
    path = next(ROOT / row[k] for k in ("ihm_path", "ihm_source", "audio_path")
                if row.get(k) and (ROOT / row[k]).is_file())
    start = max(0, end - runtime.WINDOW)
    with sf.SoundFile(path) as f:
        if f.samplerate != 16000 or f.channels != 1 or end - delay * 16 > len(f):
            raise ValueError("invalid audio")
        f.seek(start)
        clip = f.read(end - start, dtype="float32")
    return np.pad(clip, (0, end - start - len(clip)))


def identity(rows):
    return fingerprint(sha(GRAPH), dataset_key(rows, ROOT), sha(Path(__file__)), sha(Path(runtime.__file__)),
                       sha(Path(runtime.compute_whisper_log_mel_features.__code__.co_filename)), ort.__version__)


def unpack(path, rows):
    with np.load(path, allow_pickle=False) as z:
        if z["key"].item() != identity(rows) or sha(path) != path.with_suffix(".sha256").read_text():
            raise ValueError(f"stale features {path}")
        return {k: z[k] for k in OUTPUTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train = turn_rows("train")
    dev = {n: turn_rows(n) for n in FIT}
    held = turn_rows(HELD)
    guard([*held, *(r for rows in dev.values() for r in rows)]).check_rows(train)
    SplitGuard(held).check_rows(r for rows in dev.values() for r in rows)
    model = session()
    silence = runtime.features(np.empty(0, np.float32))
    for name, rows in {"train": train, **dev}.items():
        path = args.out / f"{name}.npz"
        if path.exists():
            unpack(path, rows)
            continue
        key = identity(rows)
        values = []
        for i, r in enumerate(rows):
            x = runtime.features(waveform(r))
            predictions = model.run(OUTPUTS, {"input_features": x, "agent_features": silence})
            values.append(predictions)
            if (i + 1) % 500 == 0:
                print(name, i + 1, len(rows), flush=True)
        arrays = {k: np.concatenate(v) for k, v in zip(OUTPUTS, zip(*values))}
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise ValueError(name)
        np.savez(path, key=key, **arrays)
        path.with_suffix(".sha256").write_text(sha(path))
        print(name, len(rows), "complete", flush=True)


if __name__ == "__main__":
    main()
