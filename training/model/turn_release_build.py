"""Fold the optional late-turn projection into the current Full room-filter graph.

The graph gives the estimated finish minus near-term continuation risk for
the three later reads. The host can opt in after validating its clock.
"""
from pathlib import Path
import json
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as N, TensorProto as D
import onnxruntime as ort
from cuewise import Cuewise
from .turn_remaining import P, OUT, sha

SOURCE = Path("runs/full-v098/room-filter/cuewise-full.onnx")
PARENT = "9063a1ce268f0f0667098142113dd0fc12de459869e118f2fa6a122d87ded649"
DEST = OUT / "candidate"
MODEL = DEST / "cuewise-full.onnx"
OUTPUT = "late_turn_margin"


def build():
    report = json.loads((OUT/"release.json").read_text())
    if sha(SOURCE) != PARENT or sha(OUT/"weights.npz") != report["scores"]:
        raise ValueError("changed weights")
    if any(v["extra_cuts"] for v in report["screened"]["sets"].values()):
        raise ValueError("unqualified timing rule")
    w = np.load(OUT/"weights.npz", allow_pickle=False)["w"]
    if w.shape != (517,2) or not np.isfinite(w).all():
        raise ValueError("bad projection")
    m = onnx.load(SOURCE)
    g = m.graph

    def tensor(name, data):
        name = "timing." + name
        g.initializer.append(N.from_array(np.asarray(data, np.float32), name))
        return name

    def op(kind, name, *inputs, **kwargs):
        target = "timing." + name
        g.node.append(H.make_node(kind, inputs, [target], name=target, **kwargs))
        return target

    axis = "timing.axis"
    g.initializer.append(N.from_array(np.asarray([1],np.int64),axis))
    p = op("Concat", "pair", op("Unsqueeze","end","end_of_turn",axis),
           op("Unsqueeze","continue","will_continue",axis),axis=1)
    p = op("Clip", "bounded", p, tensor("epsilon", 1e-6),tensor("upper", 1-1e-6))
    odds = op("Div", "odds", p, op("Sub","inverse",tensor("one",1.),p))
    logits = op("Log","logits",odds)
    hidden = op("Concat","hidden",P.POOL,P.FINISH_HIDDEN,P.CONTINUE_HIDDEN,axis=1)
    x = op("Concat","features",hidden,logits,axis=1)
    matrix = op("MatMul","shared",x,tensor("weights",w[:514]))
    common = op("Unsqueeze","read_axis",matrix,axis)
    bias = w[-1] + np.vstack((np.zeros(2),w[514:516]))
    estimates = op("Add","predictions",common,tensor("bias",bias))
    bounded = op("Clip","clipped",estimates,tensor("zero",0.),"timing.one")
    g.node.append(H.make_node("MatMul",[bounded,tensor("margin",[1.,-1.])],[OUTPUT],name=OUTPUT))
    g.output.append(H.make_tensor_value_info(OUTPUT, D.FLOAT, ["batch",3]))
    m.metadata_props.add(key="cuewise.late_turn",value=json.dumps(dict(
        reads=[500,800,1200], thresholds=report["screened"]["rule"],
        version=1, status="offline-development", parent=PARENT)))
    onnx.checker.check_model(m, full_check=True)
    return m


def main():
    from wide_fast_probe import inputs
    ort.set_default_logger_severity(3)
    DEST.mkdir(exist_ok=True)
    data = build().SerializeToString()
    if MODEL.exists() and data != MODEL.read_bytes():
        raise ValueError("candidate already exists")
    if not MODEL.exists():
        MODEL.write_bytes(data)
    old = Cuewise.load(SOURCE,threads=2)
    new = Cuewise.load(MODEL,threads=2)
    if new._outputs != old._outputs+[OUTPUT]:
        raise ValueError("unexpected outputs")
    ref = Cuewise.load(OUT.parent/"pool/probe.onnx",threads=2)
    w = np.load(OUT/"weights.npz", allow_pickle=False)["w"]
    error = 0.
    for i,feed in enumerate(inputs(24)):
        base = old._session.run(None,feed)
        current = new._session.run(None,feed)
        for key,a,b in zip(old._outputs,base,current[:-1],strict=True):
            if a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
                raise ValueError("altered "+key)
        hidden = ref._session.run([P.POOL,P.FINISH_HIDDEN,P.CONTINUE_HIDDEN],feed)
        h = np.concatenate(hidden, axis=1)
        logits = P.logit(np.array(base[:2],dtype=float).T)
        expected = np.clip((np.c_[h,logits]@w[:514])[:,None,:]+w[-1]+np.vstack((np.zeros(2),w[514:516])),0,1)
        np.testing.assert_allclose(current[-1], expected[...,0]-expected[...,1], rtol=0, atol=1e-5)
        error = max(error,float(np.max(abs(current[-1]-expected[...,0]+expected[...,1]))))
    result = dict(parent=PARENT, graph=sha(MODEL), code=sha(__file__), windows=i+1,
                  unchanged=old._outputs, max_error=error, weights=sha(OUT/"weights.npz"))
    (DEST/"build.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
