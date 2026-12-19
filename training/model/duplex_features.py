"""Cache frozen Full activations. Paired clean and echo trials share a 500ms onset."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from cuewise import runtime
from .fresh_calls import WORK
from .full_records import ROOT, OUT, FLOOR, records, sample, guard
from .full_skills import clips
from .integrity import sha, dataset_key, fingerprint

SOURCE = OUT / "voice/cuewise-full.onnx"
EMBED = ("/echo/ReduceMean_47_output_0", "/floor_head/floor_head.5/Mul_1_output_0",
         "/Div_output_0", "/Sub_output_0", "short.cos0", "short.cos1", "short.direct")
KEYS = ("room", "floor", "logits", "raw", "match", "tail", "direct")
NAMES = (*EMBED, "echo", "barge_in", "backchannel")


def extractor():
    if sha(SOURCE) != json.loads((WORK / "plan.json").read_text())["source"]:
        raise ValueError("different source")
    graph = onnx.load(SOURCE)
    for name, size in zip(EMBED, (96, 64, 3, None, 41, 41, None)):
        shape = ["batch", size] if size else ["batch"]
        graph.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])


def datasets(split):
    train = split == "train"
    # These are the original, previously examined validation sets. No fresh speakers.
    sets = {"echo": sample(records("echo", split), 1800 if train else 1200)}
    for name in FLOOR:
        rows = [r for r in records(name, split) if r["reaction_s"] == .5
                and r["overlap_class"] in ("barge_in", "backchannel")]
        sets[name] = sets[name + "_mixed"] = sample(rows, 500 if train else len(rows))
    if any(r.get("split", split if name == "echo" else None) != split for name, rows in sets.items() for r in rows):
        raise ValueError("wrong split")
    return sets


def compute(model, mic, ref):
    feeds = {"input_features": runtime.features(mic), "agent_features": runtime.features(
             ref if ref is not None else np.zeros(0, dtype=np.float32))}
    return [v.reshape(-1) for v in model.run(list(NAMES), feeds)]


def key(name, rows):
    mods = ("duplex_features", "full_skills", "data", "echo_data", "echoed", "augment")
    return fingerprint(sha(SOURCE), dataset_key(rows, ROOT, paired=name.endswith("_mixed")),
                       [sha(Path(__file__).with_name(m + ".py")) for m in mods],
                       sha(runtime.compute_whisper_log_mel_features.__code__.co_filename), ort.__version__)


def read(name, split, rows):
    path = WORK / f"{split}-{name}.npz"
    if sha(path) != path.with_suffix(".sha256").read_text():
        raise ValueError("corrupt feature cache")
    with np.load(path, allow_pickle=False) as f:
        if f["key"].item() != key(name, rows):
            raise ValueError("stale cache")
        return {n: f[n] for n in f.files if n != "key"}


def main():
    model = extractor()
    groups = {s: datasets(s) for s in ("train", "val")}
    guard(r for rows in groups["val"].values() for r in rows).check_rows(
        r for rows in groups["train"].values() for r in rows)
    for split, sets in groups.items():
        for name, rows in sets.items():
            path = WORK / f"{split}-{name}.npz"
            if path.exists():
                read(name, split, rows)
                continue
            values = []
            for i, (mic, ref, y) in enumerate(clips(name, rows)):
                values.append(compute(model, mic, ref) + [y, rows[i].get("kind") == "double_talk"])
                if (i + 1) % 500 == 0:
                    print(split, name, i + 1, flush=True)
            cols = [*KEYS, "echo", "barge", "ack", "truth", "talk"]
            data = {k: np.stack(v).reshape(len(rows), -1) for k, v in zip(cols, zip(*values))}
            if not all(np.isfinite(v).all() for v in data.values()):
                raise ValueError("invalid activation")
            with path.open("xb") as out:
                np.savez(out, key=key(name, rows), **data)
            path.with_suffix(".sha256").write_text(sha(path))
            print(split, name, len(rows), "saved", flush=True)


if __name__ == "__main__":
    main()
