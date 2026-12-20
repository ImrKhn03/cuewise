"""Record development scores from caller audio using the adaptive VAD and 32 ms packets.

No labels are used for detection or inference. Keep all pauses, including those
without a matching label, for the timing comparison. No external providers.
"""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise, runtime
from model import turn_pool as P, turn_release_build as B, turn_prosody as A
from model.integrity import fingerprint, sha
from turn_vad_clock import detect

OUT = A.POOL.parent / "finish"
TICKS = (224, 512, 800, 1216, 480)
OUTPUTS = (P.POOL, P.FINISH_HIDDEN)


def tracks(name):
    result = defaultdict(list)
    for row in P.select(A.ROOT / "manifests" / name / "val.jsonl"):
        path = next(A.ROOT / row[k] for k in ("ihm_path", "ihm_source", "audio_path")
                    if row.get(k) and (A.ROOT / row[k]).is_file())
        result[path].append(row)
    return result


def probe():
    if sha(B.SOURCE) != B.PARENT:
        raise ValueError("wrong Full graph")
    model = onnx.load(B.SOURCE)
    for node, width in zip(OUTPUTS, (P.WIDTH, P.HIDDEN), strict=True):
        model.graph.output.append(onnx.helper.make_tensor_value_info(node, onnx.TensorProto.FLOAT, [None, width]))
    data = model.SerializeToString()
    path = OUT / "finish-probe.onnx"
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data:
        raise ValueError("stale probe")
    return Cuewise.load(path, threads=4)


def record(engine, pcm):
    events = [(a,b) for a,b in detect(engine, pcm) if b-a > min(TICKS)]
    values = np.full((len(events), len(TICKS), P.WIDTH + P.HIDDEN + 2), np.nan, np.float32)
    for i,(end,until) in enumerate(events):
        for j,ms in enumerate(TICKS):
            if end + ms >= until:
                continue
            pos = (end+ms)*16
            if pos > len(pcm):
                raise ValueError("incomplete window")
            x = pcm[max(0, pos-runtime.WINDOW):pos].astype(np.float32) / 32768.
            y = engine._run(x, None)
            values[i,j] = np.concatenate([y[k].ravel() for k in ("end_of_turn", "will_continue", *OUTPUTS)])
    return np.array(events, np.int64).reshape(-1,2), values


def read(name, i, path, engine=None):
    dest = OUT / f"{name}-{i:02}.npz"
    code = Path(runtime.__file__).parent
    key = fingerprint(sha(__file__), sha(detect.__code__.co_filename), sha(B.SOURCE), sha(path),
                      [sha(p) for p in sorted(code.glob("*.py"))], ort.__version__, TICKS, OUTPUTS)
    if not dest.exists() and engine is not None:
        pcm, rate = sf.read(path, dtype="int16")
        if rate != 16000 or pcm.ndim != 1:
            raise ValueError("unexpected audio")
        events, values = record(engine, pcm)
        with dest.open("xb") as f:
            np.savez(f, events=events, values=values)
        dest.with_suffix(".json").write_text(json.dumps(dict(key=key, digest=sha(dest))))
    if json.loads(dest.with_suffix(".json").read_text()) != dict(key=key, digest=sha(dest)):
        raise ValueError("stale recording")
    with np.load(dest, allow_pickle=False) as saved:
        events, values = saved["events"], saved["values"]
    present = events[:,0,None] + np.array(TICKS) < events[:,1,None]
    if not np.isfinite(values[present]).all() or not np.isnan(values[~present]).all():
        raise ValueError("read outside a pause")
    return events, values


if __name__ == "__main__":
    ort.set_default_logger_severity(3)
    OUT.mkdir(exist_ok=True)
    engine = probe()
    for name in P.FIT:
        group = tracks(name)
        for i,path in enumerate(group):
            events, values = read(name, i, path, engine)
            print(name, i+1, "/", len(group), len(events), "pauses", np.isfinite(values[:,:,0]).sum(), "reads", flush=True)
