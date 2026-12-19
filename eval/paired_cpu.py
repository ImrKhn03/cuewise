"""Verify exact CPU repacking, then measure the resulting graph separately."""
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort

from model import paired_build as B, wide_fast as F
from model.integrity import sha
import wide_fast_probe as probe

OUT = B.OUT / "cpu"
MODEL = OUT / B.MODEL.name


def packed():
    return F.optimize(onnx.load(B.MODEL),["convkernel"])


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(),options,providers=["CPUExecutionProvider"])


def verify():
    manifest = json.loads((B.OUT/"numeric.json").read_text())
    if manifest["graph"] != sha(B.MODEL):
        raise ValueError("missing graph checks")
    model = packed()
    parent, fast = [session(m) for m in (onnx.load(B.MODEL),model)]
    names = [o.name for o in parent.get_outputs()]
    if len(names)!=11 or [o.name for o in fast.get_outputs()]!=names:
        raise ValueError("missing outputs")
    modes = {}
    count = 0
    for feed in probe.inputs(144):
        a,b = [s.run(None,feed) for s in (parent,fast)]
        for name,x,y in zip(names,a,b,strict=True):
            if not np.isfinite(x).all() or x.dtype!=y.dtype or x.shape!=y.shape or x.tobytes()!=y.tobytes():
                raise ValueError(f"changed {name} in window {count}")
        mode = "batch" if len(feed["input_features"])>1 else next(
            (k for k in ("live_request","intent_request","raw_echo_when_silent") if k in feed),"raw")
        modes[mode] = modes.get(mode,0)+1
        count += 1
    if count!=144 or len(modes)!=5:
        raise ValueError("incomplete mode coverage")
    OUT.mkdir(exist_ok=True)
    B.B.publish(MODEL,model.SerializeToString())
    record = dict(code=sha(__file__),rewrite=sha(F.__file__),inputs=sha(probe.__file__),
                  graph=sha(MODEL),parent=sha(B.MODEL),runtime=ort.__version__,
                  outputs=names,windows=count,modes=modes)
    B.B.publish(OUT/"parity.json",json.dumps(record,indent=2).encode())
    print(record,flush=True)


if __name__=="__main__":
    verify()
