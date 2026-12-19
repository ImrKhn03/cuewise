"""Apply the detector's decision to the corresponding PCM block inside Full."""
import json
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh
from . import digit_build as B
from .integrity import sha

F = B.F
OUT = F.ROOT / "filtered"
MODEL = OUT / "cuewise-full.onnx"


def assemble():
    info = json.loads((F.ROOT/"build.json").read_text())
    for path,key in [(B.__file__,"code"),(F.__file__,"encoder"),(F.PARENT,"parent"),
                     (F.MODEL,"graph"),(B.WEIGHTS,"weights")]:
        if sha(path)!=info[key]:
            raise ValueError("changed projection source "+key)
    with np.load(B.WEIGHTS) as w:
        model = B.build(info["settings"],w["a"],w["b"])
    if model.SerializeToString()!=F.MODEL.read_bytes():
        raise ValueError("projection cannot be reproduced")
    # A caller using the ordinary decision path has no PCM to return.
    # Only a mono streaming read supplies a block co-timed with input_features.
    g = model.graph
    g.input.append(h.make_tensor_value_info("privacy_pcm",onnx.TensorProto.INT32,["batch",F.STEP]))
    def const(name,array):
        g.initializer.append(nh.from_array(np.asarray(array),name))
    const("privacy_pcm",np.zeros((1,F.STEP),np.int32))
    const("digits.silence",np.int32(0))
    const("digits.threshold",np.float32(info["settings"]["threshold"]))
    const("digits.shape",np.array([-1,1],np.int64))
    # 80 ms moving average, followed by the maximum over the context.
    g.node.extend([
        h.make_node("Transpose",[B.OUTPUT],["digits.time_major"],perm=[0,2,1]),
        h.make_node("AveragePool",["digits.time_major"],["digits.smooth"],kernel_shape=[4],strides=[1]),
        h.make_node("GlobalMaxPool",["digits.smooth"],["digits.maximum"]),
        h.make_node("Reshape",["digits.maximum","digits.shape"],["digits.level"]),
        h.make_node("Less",["digits.level","digits.threshold"],["digits.pass"]),
        h.make_node("Where",["digits.pass","privacy_pcm","digits.silence"],["masked_pcm"]),
    ])
    g.output.append(h.make_tensor_value_info("masked_pcm",onnx.TensorProto.INT32,["batch",F.STEP]))
    meta = {v.key:v.value for v in model.metadata_props}
    meta["cuewise.masked_pcm"] = "digit_preview_240_v1"
    h.set_model_props(model,meta)
    onnx.checker.check_model(model,full_check=True)
    return model


def build():
    model = assemble()
    net = F.session(model)
    silent = F.runtime.features(np.zeros(128000,"f"))
    net.run(None,{"input_features":silent,"agent_features":silent})
    OUT.mkdir(exist_ok=True)
    raw = model.SerializeToString()
    if MODEL.exists() and MODEL.read_bytes()!=raw:
        raise FileExistsError(MODEL)
    if not MODEL.exists():
        with MODEL.open("xb") as f:
            f.write(raw)
    print(MODEL,sha(MODEL))


if __name__=="__main__":
    build()
