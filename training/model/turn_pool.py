"""New pooling on the frozen Full encoder: save small summaries of its frames at each engine read, then fit
least-squares turn readouts on them. No change to the encoder or to any existing output.

    PYTHONPATH=training:python .venv-train/bin/python -m model.turn_pool extract --out runs/delay-plan/pool
    PYTHONPATH=training:python .venv-train/bin/python -m model.turn_pool fit --out runs/delay-plan/pool

Readouts are fitted on training-split calls and compared with the parent on the validation calls of the
development sets only. The encoder was trained on the training splits, so fits look better there than on new calls.
Each readout keeps the parent's own turn score as an unshrunk input, so heavy shrinkage falls back to the parent's
ranking instead of below it. The first read is fitted apart from the later reads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

from cuewise import runtime
from .integrity import SplitGuard, dataset_key, fingerprint, sha
from .parent_reads import PARENT, clips
from .record_reads import FIT, READS, select

FRAMES = "/encoder/layer_norm/LayerNormalization_output_0"
POOL = "/ReduceSum_output_0"
FINISH_HIDDEN = "/classifier/classifier.5/Mul_1_output_0"
CONTINUE_HIDDEN = "/continue_head/continue_head.5/Mul_1_output_0"
PROBES = (FRAMES, POOL, FINISH_HIDDEN, CONTINUE_HIDDEN)
SCALES = (12, 25, 50, 100, 200)
TRAIN = ("otospeech_280h", "otospeech_task", "perit", "open_yap")
HELD = "otospeech_280h_held"
PER_SESSION = 25
WIDTH, HIDDEN = 384, 64
BLOCKS = {"last_frame": WIDTH, **{f"mean_{k * 20}ms": WIDTH for k in SCALES}, "pool": WIDTH,
          "finish_hidden": HIDDEN, "continue_hidden": HIDDEN}
SUBSETS = {"pool": ("pool",), "pool_and_heads": ("pool", "finish_hidden", "continue_hidden"),
           "frames": ("last_frame", *(f"mean_{k * 20}ms" for k in SCALES)), "all": tuple(BLOCKS)}
LAMBDAS = (1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6)


def probe_graph(parent: Path) -> onnx.ModelProto:
    model = onnx.load(parent)
    for name in PROBES:
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    return model


def summaries(frames: np.ndarray, pool: np.ndarray, finish: np.ndarray, hold: np.ndarray) -> np.ndarray:
    """One vector per window from the encoder's frames (time x width) and the existing pooled and head states."""
    parts = [frames[-1], *(frames[-k:].mean(axis=0) for k in SCALES), pool.reshape(-1), finish.reshape(-1),
             hold.reshape(-1)]
    return np.concatenate(parts).astype(np.float32)


def columns(subset: str) -> np.ndarray:
    edges = np.cumsum([0, *BLOCKS.values()])
    spans = dict(zip(BLOCKS, zip(edges[:-1], edges[1:])))
    return np.concatenate([np.arange(*spans[name]) for name in SUBSETS[subset]])


def training_rows(root: Path, name: str, per_session: int = PER_SESSION) -> list[dict]:
    path = root / "manifests" / name / "train.jsonl"
    with path.open() as f:
        rows = [r for r in map(json.loads, f) if r.get("event") == "pause" and r.get("split") == "train"
                and isinstance(r.get("end_of_turn"), bool) and not (r.get("self_bc_like") or r.get("onset_in_overlap"))
                and (r.get("pause_s") is None or r["pause_s"] > READS[0] / 1000)
                and any(r.get(k) and (root / r[k]).is_file() for k in ("ihm_path", "ihm_source", "audio_path"))]
    kept, counts = [], {}
    for r in sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest()):
        if counts.get(r["session"], 0) < per_session:
            kept.append(r)
            counts[r["session"]] = counts.get(r["session"], 0) + 1
    return kept


def extract(rows, root: Path, session: onnxruntime.InferenceSession, silence: np.ndarray):
    vectors, meta = [], []
    names = ["end_of_turn", "will_continue", *PROBES]
    for i, row in enumerate(rows):
        for ms, clip in clips(row, root):
            eot, hold, frames, pool, finish, cont = session.run(names, {"input_features": runtime.features(clip),
                                                                       "agent_features": silence})
            vectors.append(summaries(frames[0], pool, finish, cont))
            meta.append((i, ms, float(eot.reshape(-1)[0]), float(hold.reshape(-1)[0])))
        if (i + 1) % 500 == 0 or i + 1 == len(rows):
            print(i + 1, "/", len(rows), flush=True)
    return np.array(vectors, dtype=np.float16), np.array(meta, dtype=np.float64)


def standardize(train: np.ndarray, *others: np.ndarray):
    mean, scale = train.mean(axis=0), train.std(axis=0) + 1e-6
    return [(x - mean) / scale for x in (train, *others)], (mean, scale)


def gram(x: np.ndarray, y: np.ndarray):
    design = np.hstack([x, np.ones((len(x), 1))])
    return design.T @ design, design.T @ (2.0 * y - 1.0), len(x)


def solve(normal: np.ndarray, target: np.ndarray, rows: int, lam: float, free: int = 0) -> np.ndarray:
    """Ridge weights with a bias column. The last `free` columns before the bias are not penalized."""
    penalty = np.full(len(normal), lam * rows / 1000)
    penalty[len(normal) - 1 - free:] = 0
    return np.linalg.solve(normal + np.diag(penalty), target)


def ridge(x: np.ndarray, y: np.ndarray, lam: float, free: int = 0) -> np.ndarray:
    return solve(*gram(x, y), lam, free)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def score(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x @ w[:-1] + w[-1]


def auroc(value: np.ndarray, label: np.ndarray) -> float:
    label = label.astype(bool)
    if label.all() or not label.any():
        return float("nan")
    rank = value.argsort().argsort() + 1.0
    positives = label.sum()
    return float((rank[label].sum() - positives * (positives + 1) / 2) / (positives * (~label).sum()))


def folds(sessions: np.ndarray, k: int = 5) -> np.ndarray:
    keys = {s: int(hashlib.sha256(s.encode()).hexdigest(), 16) % k for s in np.unique(sessions)}
    return np.array([keys[s] for s in sessions])


def choose_lambda(x: np.ndarray, y: np.ndarray, sessions: np.ndarray, free: int = 0) -> tuple[float, dict]:
    fold = folds(sessions)
    out = {lam: np.zeros(len(y)) for lam in LAMBDAS}
    for k in np.unique(fold):
        train, test = fold != k, fold == k
        (a, b), _ = standardize(x[train], x[test])
        normal = gram(a, y[train])
        for lam in LAMBDAS:
            out[lam][test] = score(b, solve(*normal, lam, free))
    result = {lam: auroc(out[lam], y) for lam in LAMBDAS}
    return max(result, key=lambda lam: result[lam]), {str(k): round(v, 4) for k, v in result.items()}


def load_split(out: Path, name: str):
    with np.load(out / f"{name}.npz", allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def inputs(data: dict, cols: np.ndarray) -> np.ndarray:
    return np.hstack([data["x"][:, cols].astype(np.float32), logit(data["meta"][:, 2])[:, None].astype(np.float32)])


PHASES = {"first_read": lambda meta: meta[:, 1] == READS[0], "later_reads": lambda meta: meta[:, 1] > READS[0]}


def fit(out: Path, root: Path) -> dict:
    rows = {n: training_rows(root, n) for n in TRAIN}
    train = {n: load_split(out, f"train-{n}") for n in TRAIN}
    meta = np.vstack([t["meta"] for t in train.values()])
    y = np.concatenate([[rows[n][int(i)]["end_of_turn"] for i in t["meta"][:, 0]]
                        for n, t in train.items()]).astype(float)
    sessions = np.concatenate([[f"{n}/{rows[n][int(i)]['session']}" for i in t["meta"][:, 0]]
                               for n, t in train.items()])
    valid = {}
    for n in FIT:
        data = load_split(out, f"val-{n}")
        vrows = select(root / "manifests" / n / "val.jsonl")
        valid[n] = (data, np.array([vrows[int(i)]["end_of_turn"] for i in data["meta"][:, 0]]))
    report = {"train_windows": len(y), "train_sessions": len(np.unique(sessions)),
              "parent_auroc_on_training_calls": {p: round(auroc(logit(meta[keep(meta), 2]), y[keep(meta)]), 4)
                                                 for p, keep in PHASES.items()},
              "subsets": {}}
    for subset in SUBSETS:
        cols = columns(subset)
        x = np.vstack([inputs(t, cols) for t in train.values()])
        report["subsets"][subset] = {}
        for phase, keep in PHASES.items():
            at = keep(meta)
            lam, cv = choose_lambda(x[at], y[at], sessions[at], free=1)
            (a,), (mean, scale) = standardize(x[at])
            w = ridge(a, y[at], lam, free=1)
            sets, pooled = {}, []
            for n, (data, label) in valid.items():
                v = keep(data["meta"])
                readout = score((inputs(data, cols)[v] - mean) / scale, w)
                parent = logit(data["meta"][v, 2])
                sets[n] = {"parent": round(auroc(parent, label[v]), 4), "readout": round(auroc(readout, label[v]), 4)}
                pooled.append((parent, readout, label[v]))
            parent, readout, label = map(np.concatenate, zip(*pooled))
            gain = auroc(readout, label) - auroc(parent, label)
            entry = {"lambda": lam, "cv_auroc": cv, "validation": sets, "pooled_gain": round(gain, 4)}
            if phase == "first_read":
                entry["passes_stop_rule"] = bool(gain >= 0.02 and all(s["readout"] >= s["parent"]
                                                                     for s in sets.values()))
            report["subsets"][subset][phase] = entry
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "fit"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    args = parser.parse_args()
    root = args.data_dir
    if args.action == "fit":
        report = fit(args.out, root)
        (args.out / "fit.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    probe = args.out / "probe.onnx"
    if not probe.exists():
        onnx.save(probe_graph(args.parent), probe)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(str(probe), options, providers=["CPUExecutionProvider"])
    silence = runtime.features(np.zeros(0, np.float32))
    held = [r for split in ("val", "test") for r in map(json.loads, (root / "manifests" / HELD / f"{split}.jsonl").open())]
    plan = [(f"val-{n}", select(root / "manifests" / n / "val.jsonl")) for n in FIT]
    plan += [(f"train-{n}", training_rows(root, n)) for n in TRAIN]
    guard = SplitGuard([r for _, rows in plan[:len(FIT)] for r in rows] + held)
    for name, rows in plan[len(FIT):]:
        guard.check_rows(rows)
    for name, rows in plan:
        path = args.out / f"{name}.npz"
        if path.exists():
            continue
        print(name, len(rows), "pauses", flush=True)
        x, meta = extract(rows, root, session, silence)
        np.savez(path, x=x, meta=meta)
        (args.out / f"{name}.json").write_text(json.dumps({
            "parent": sha(args.parent), "probe": sha(probe), "audio_rows": dataset_key(rows, root),
            "reader": sha(Path(__file__)), "key": fingerprint(name, len(rows)), "npz_sha256": sha(path)}, indent=2))


if __name__ == "__main__":
    main()
