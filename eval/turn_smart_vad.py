"""One causal Smart Turn score at Full's first VAD read, for the same caller-only events."""
import json
import numpy as np
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise
from model.integrity import sha
from model.record_reads import GRAPHS
import turn_finish_reads as R


def scores(name, i, path, engine=None):
    events, _ = R.read(name, i, path)
    source = R.OUT / f"{name}-{i:02}.npz"
    tag = dict(code=sha(__file__), model=sha(GRAPHS["smart"]), input=sha(source))
    dest = R.OUT / f"smart-{name}-{i:02}.json"
    if not dest.exists() and engine is not None:
        pcm, rate = sf.read(path, dtype="int16")
        if rate != 16000 or pcm.ndim != 1:
            raise ValueError("unexpected source")
        result = []
        for start,until in events:
            pos = (start+R.TICKS[0])*16
            if pos > len(pcm) or pos >= until*16:
                raise ValueError("missed first read")
            x = pcm[max(0,pos-128000):pos].astype(np.float32)/32768.
            result.append(engine.probabilities(x)["end_of_turn"])
        with dest.open("x") as f:
            json.dump(dict(tag=tag, values=result),f,allow_nan=False)
    saved = json.loads(dest.read_text())
    if saved["tag"] != tag or len(saved["values"]) != len(events) or not all(0 <= p <= 1 for p in saved["values"]):
        raise ValueError("stale Smart Turn scores")
    return saved["values"]


if __name__ == "__main__":
    ort.set_default_logger_severity(3)
    engine = Cuewise.load(GRAPHS["smart"],threads=3)
    for name in R.P.FIT:
        for i,path in enumerate(R.tracks(name)):
            if not (R.OUT/f"{name}-{i:02}.json").exists():
                print("Waiting for Full",name,i,flush=True)
                break
            print(name,i,len(scores(name, i, path, engine)),flush=True)
