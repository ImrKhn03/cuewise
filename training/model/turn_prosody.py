"""Step 3. Test acoustic evidence added to the best step 2 projection at 200 ms.

PYTHONPATH=training:python .venv-train/bin/python -m model.turn_prosody
Only the validation calls and the same training examples as the pool experiment.
"""
from pathlib import Path
import json

import numpy as np
import onnxruntime as ort
from cuewise import runtime
from . import turn_pool as pool, parent_reads as parent
from .integrity import sha, dataset_key, SplitGuard

ROOT = Path("training/data")
POOL = Path("runs/delay-plan/pool")
OUT = POOL.parent / "prosody"
RECORDED_READER = "1f406c4e78002cf1a432cbcc673101f25df2917e3924d636defc5e6fa5d9d58a"


def speech_run(active):
    """Length in frames of the last energy-active run. A proxy, not pitch detection."""
    indices = np.flatnonzero(active)
    if not len(indices):
        return 0
    stop = indices[-1] + 1
    return stop - int(np.flatnonzero(~np.r_[False, active[:stop]])[-1])


def prosody(mel):
    """Energy, tilt, local contrasts, modulation and terminal activity. No future samples."""
    if mel.shape != (80, 800) or not np.isfinite(mel).all():
        raise ValueError("expected 8 seconds of log mel features")
    # Runtime features are (log10(power) + 4) / 4. The scale cancels in contrasts.
    power = np.power(10., 4 * (mel[:, -320:] - mel.max()))
    energy = np.log10(power.sum(0))
    bands = np.log10(power.reshape(4, 20, -1).sum(1))
    tilt = bands[0] - bands[-1]
    curves = np.vstack((energy, tilt, bands, mel[:, -320:].max(0) - mel[:, -320:].mean(0)))
    prior = curves[:, :-20]
    end = prior[:, -30:]
    slope = np.linspace(-1, 1, 30)
    measures = [end @ slope / (slope @ slope), end.mean(1) - prior.mean(1),
                end[:, -8:].mean(1) - end[:, :8].mean(1), end.std(1),
                curves[:, -16:].mean(1) - end.mean(1)]
    for length in (50, 100, 300):
        history = prior[:, -length:]
        measures.extend([history.mean(1), history.std(1), np.abs(np.diff(history)).mean(1)])
    # Require at least a small drop within the observed audio before counting
    # a run. Bridge isolated 10 ms holes in the energy contour.
    smooth = np.convolve(energy, np.ones(3)/3, mode="valid")
    for db in (10, 20, 30):
        active = (smooth > smooth.max() - db/10) & (smooth > smooth.min() + .3)
        measures.append([speech_run(active[:-18]), active[-48:-18].mean(),
                         active[-118:-18].mean(), active[-18:].mean()])
    return np.concatenate(measures).astype(np.float32)


def splits():
    result = {f"val-{n}":pool.select(ROOT / "manifests" / n / "val.jsonl") for n in pool.FIT}
    guard = SplitGuard([row for rows in result.values() for row in rows])
    for n in pool.TRAIN:
        rows = pool.training_rows(ROOT, n)
        guard.check_rows(rows)
        result[f"train-{n}"] = rows
    return result


def checked(name, rows):
    info = json.loads((POOL / f"{name}.json").read_text())
    if (info["parent"] != sha(pool.PARENT) or info["probe"] != sha(POOL / "probe.onnx")
            or info["reader"] not in (RECORDED_READER, sha(pool.__file__)) or info["audio_rows"] != dataset_key(rows, ROOT)
            or info["npz_sha256"] != sha(POOL / f"{name}.npz")):
        raise ValueError("stale pool cache for " + name)
    stored = pool.load_split(POOL, name)
    keep = stored["meta"][:, 1] == pool.READS[0]
    meta = stored["meta"][keep]
    if not np.array_equal(meta[:, 0], np.arange(len(rows))):
        raise ValueError("incorrect row order")
    # The step 2 script was edited after recording. Check cached summaries
    # against fresh inference, and all validation scores against step 0.
    if name.startswith("val-"):
        actual = parent.saved(POOL.parent / "reads", name[4:], rows, ROOT, pool.PARENT)
        np.testing.assert_array_equal(meta[:, 2:4], actual[:, 0, :2])
    if info["reader"] != sha(pool.__file__):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        session = ort.InferenceSession(str(POOL / "probe.onnx"), options, providers=["CPUExecutionProvider"])
        silence = runtime.features(np.zeros(0, np.float32))
        for i in np.linspace(0, len(rows)-1, 9, dtype=int):
            _, audio = next(pool.clips(rows[i], ROOT))
            outputs = session.run(list(pool.PROBES), {"input_features":runtime.features(audio), "agent_features":silence})
            summary = pool.summaries(outputs[0][0], *outputs[1:]).astype(np.float16)
            np.testing.assert_array_equal(summary, stored["x"][np.flatnonzero(keep)[i]])
    x = pool.inputs(stored, pool.columns("pool_and_heads"))[keep]
    return x, meta, info


def features(name, rows, info):
    path = OUT / f"{name}.npz"
    tag = dict(pool=info["npz_sha256"], code=sha(__file__), reader=sha(parent.__file__),
               runtime=sha(runtime.__file__), extractor=sha(runtime.compute_whisper_log_mel_features.__code__.co_filename))
    if not path.exists():
        vectors = []
        for row in rows:
            ms, audio = next(pool.clips(row, ROOT))
            if ms != 200:
                raise ValueError("incorrect read")
            vectors.append(prosody(runtime.features(audio)[0]))
        np.savez(path, x=np.stack(vectors))
        path.with_suffix(".json").write_text(json.dumps(dict(tag, digest=sha(path)), indent=2))
    if json.loads(path.with_suffix(".json").read_text()) != dict(tag, digest=sha(path)):
        raise ValueError("stale acoustic features for " + name)
    with np.load(path, allow_pickle=False) as cache:
        return cache["x"]


def main():
    OUT.mkdir(exist_ok=True)
    for name, rows in splits().items():
        _, _, info = checked(name, rows)
        x = features(name, rows, info)
        print(name, x.shape, flush=True)


if __name__ == "__main__":
    main()
