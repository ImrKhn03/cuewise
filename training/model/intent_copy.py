"""Transplant the Pipecat intent path intact, including its own feature coordinates."""
from pathlib import Path
import json

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
from .integrity import sha

WORK = Path("runs/full-v095")
PARENT = Path("runs/full-v094/timed/cuewise-full.onnx")
SOURCE = Path.home()/".cache/cuewise/outside/pipecat-ai_backchannel-detector/backchannel-fp32.onnx"
N = 16000


def plan():
    config = json.loads((WORK/"plan.json").read_text())
    if sha(SOURCE) != config["sha256"] or sha(PARENT) != config["parent"]:
        raise ValueError("different donor or parent")
    return config


def state():
    # Fixed playback prior for every window. Never infer the answer from whether
    # the incumbent stopped speaking, which enters the human-conversation label.
    a = np.zeros((1, N//320, 8), np.float32)
    a[..., 0] = 1.
    a[..., 1:3] = (np.arange(1, N//320+1) / 250)[:, None]
    return a


def donor():
    """Vectorize 25 streaming steps. Discard the unused VAD, VAP and outgoing caches."""
    plan()
    m = onnx.load(SOURCE, load_external_data=False)
    if [(v.domain,v.version) for v in m.opset_import] != [("",17)]:
        raise ValueError("unexpected donor ops")
    g = m.graph
    keep = {"intent"}
    nodes = []
    for n in reversed(g.node):
        if keep.intersection(n.output):
            nodes.append(n)
            keep.update(n.input)
    init = [v for v in g.initializer if v.name in keep]
    for inp in g.input:
        if inp.name == "chunk":
            continue
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        val = state() if inp.name == "bot_state" else np.zeros(shape, np.float32)
        init.append(nh.from_array(val, inp.name))
    path = h.make_graph(nodes[::-1], "intent_window",
                        [h.make_tensor_value_info("chunk", onnx.TensorProto.FLOAT, [1,N])],
                        [h.make_tensor_value_info("intent", onnx.TensorProto.FLOAT, [1,N//320,5])],
                        initializer=init)
    m.graph.CopyFrom(path)
    onnx.checker.check_model(m,full_check=True)
    return m


def window(x):
    a = np.asarray(x[-N:],dtype=np.float32)
    return np.pad(a,(N-len(a),0))[None,:]


def compare():
    import onnxruntime as ort
    m = donor()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    a,b = [ort.InferenceSession(p,opts,providers=["CPUExecutionProvider"])
           for p in (str(SOURCE),m.SerializeToString())]
    errors = []
    for scale in [0.,.01,.1,.8]:
        mic = np.random.default_rng(47).uniform(-scale,scale,(1,N)).astype("f")
        feeds = {v.name:np.zeros(v.shape,np.float32) for v in a.get_inputs()[2:]}
        values = []
        for i in range(N//640):
            feeds.update(chunk=mic[:,i*640:(i+1)*640],bot_state=state()[:,2*i:2*i+2])
            outs = dict(zip([v.name for v in a.get_outputs()],a.run(None,feeds)))
            values.append(outs["intent"])
            feeds = {k.removesuffix("_out"):v for k,v in outs.items() if k.endswith("_out")}
        y = b.run(None,{"chunk":mic})[0]
        x = np.concatenate(values,axis=1)
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-5)
        errors.append(float(np.max(np.abs(x-y))))
    return {"max_error":max(errors),"frames":len(errors)*N//320,
            "copied_values":sum(nh.to_array(v).size for v in m.graph.initializer
                                if v.name.startswith(("net.","onnx::")))}


if __name__ == "__main__":
    print(compare())
