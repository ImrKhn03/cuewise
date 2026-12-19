"""Fixed intent and activity weights from the same causal donor for a later read."""
from pathlib import Path
import json
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
import onnxruntime as ort

from .intent_copy import donor, SOURCE, PARENT, plan, sha, window

WORK=Path("runs/full-v096")
DEST=WORK/"candidate/cuewise-full.onnx"


def verify():
    plan()
    lock=json.loads((WORK/"freeze.json").read_text())
    for name,digest in lock["files"].items():
        if sha(name)!=digest:
            raise ValueError("changed source "+name)
    return lock


def dual():
    """Reuse the original 5-way intent classifier and the donor's auxiliary speech projection."""
    m=donor()
    g=m.graph
    original=onnx.load(SOURCE,load_external_data=False)
    seen={s for node in g.node for s in node.output}|{t.name for t in g.initializer}
    needed={"vad"}
    extra=[]
    for n in reversed(original.graph.node):
        if needed.intersection(n.output) and not seen.intersection(n.output):
            extra.append(n)
            needed.update(n.input)
    g.initializer.extend([v for v in original.graph.initializer if v.name in needed-seen])
    g.node.extend(extra[::-1])
    g.output.append(h.make_tensor_value_info("vad",T.FLOAT,[1,50]))
    onnx.checker.check_model(m,full_check=True)
    return m


def scorer():
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    return ort.InferenceSession(dual().SerializeToString(),opts,providers=["CPUExecutionProvider"])


def curves(session,x):
    intent,speech=session.run(None,{"chunk":window(x[-12800:])})
    return np.stack([intent[0,:,2]+intent[0,:,3],speech[0]])
