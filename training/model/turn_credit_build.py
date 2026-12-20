"""Export a research-only, bounded deadline correction inside one Full graph.

This output never replaces a calibrated probability. Use only for general
turns on the 32 ms repeated clock. Existing clients ignore the extra output.
"""
import json
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as H, numpy_helper as N, TensorProto as D

from cuewise import Cuewise
from . import turn_release_build as B, turn_value as M
from .integrity import sha

DEST = M.OUT/"constrained"
MODEL = DEST/"cuewise-full-early.onnx"
OUTPUT = "early_reply_ms"
PACKETS = [224,480,800,1216]
SOURCE = DEST/"credit.json"


def tensors():
    import turn_credit as C
    import turn_safe
    report = json.loads(SOURCE.read_text())
    w,specs = C.S.inputs()
    if (report["original"]!=B.PARENT or sha(B.SOURCE)!=B.PARENT or report["source"]!=sha(C.__file__)
            or report["selector"]!=sha(turn_safe.__file__)
            or report["model"]!=sha(M.OUT/"solve.npz")):
        raise ValueError("changed graph, selection or fit")
    parameters = []
    for j,rule in enumerate(report["selected"]):
        m, radius = C.matrix(w,specs,j,[rule])
        parameters.append((m[:,0],radius[0]))
    vectors, radii = zip(*parameters)
    return np.stack(vectors,axis=1),np.asarray(radii)


def build():
    weights,radii = tensors()
    if weights.shape!=(451,4) or not np.isfinite(weights).all():
        raise ValueError("wrong shapes or non-finite values")
    model = onnx.load(B.SOURCE)
    g = model.graph

    def const(key, value, dtype=np.float32):
        name = "advance."+key
        g.initializer.append(N.from_array(np.asarray(value,dtype),name))
        return name

    def op(kind,key,*args,**attrs):
        name = "advance."+key
        g.node.append(H.make_node(kind,list(args),[name],name=name,**attrs))
        return name

    one = const("one",1.)
    p = op("Unsqueeze","p","end_of_turn",const("axis",[1],np.int64))
    bounded = op("Clip","bound",p,const("epsilon",1e-6),const("upper",1-1e-6))
    odds = op("Div","odds",bounded,op("Sub","other",one,bounded))
    z = op("Clip","logit",op("Log","log",odds),const("min",-5.),const("max",5.))
    inputs = op("Concat","features",B.P.POOL,B.P.FINISH_HIDDEN,p,z,axis=1)
    gain = op("Gemm","gain",inputs,const("coefficients",weights[:-1]),const("bias",weights[-1]))
    blocks = op("Round","blocks",op("Mul","units",op("Relu","positive",gain),const("units_per_sec",250.)))
    credit = op("Mul","credit",blocks,const("unit_ms",4.))
    ticks = const("ticks",PACKETS)
    # An action outside this read's interval belongs to a later read.
    # Return only an advance in milliseconds, capped at the elapsed deadline.
    delta = op("Sub","difference",const("target",M.F.logit(.81)),z)
    raw = op("Ceil","deadline",op("Mul","millis",delta,const("scale",1000./3)))
    available = op("Sub","remaining",raw,ticks)
    eligible = op("LessOrEqual","close",available,const("radius",radii))
    amount = op("Min","advance",credit,op("Relu","remaining_positive",available))
    g.node.append(H.make_node("Where",[eligible,amount,const("zero",0.)],[OUTPUT],name=OUTPUT))
    g.output.append(H.make_tensor_value_info(OUTPUT,D.FLOAT,["batch",4]))
    model.metadata_props.add(key="cuewise.early_reply",value=json.dumps(dict(
        status="offline-development", profile="general",packet_ms=32,scheduled_ms=[200,480,800,1200],
        elapsed_ms=PACKETS,output=OUTPUT,units="milliseconds to subtract from reply_after_ms, never before this packet",
        threshold=.81,slope=3.,timeout_ms=1500,max_hold_ms=0,parent=B.PARENT)))
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    from wide_fast_probe import inputs
    ort.set_default_logger_severity(3)
    graph = build().SerializeToString()
    if not MODEL.exists():
        with MODEL.open("xb") as f:
            f.write(graph)
    if MODEL.read_bytes()!=graph:
        raise ValueError("different build at output path")
    before = Cuewise.load(B.SOURCE, threads=2)
    after = Cuewise.load(MODEL,threads=2)
    if after._outputs != before._outputs+[OUTPUT]:
        raise ValueError("output contract changed")
    changed = 0
    for i,feed in enumerate(inputs(24)):
        expected = before._session.run(None,feed)
        actual = after._session.run(None,feed)
        for name,a,b in zip(before._outputs,expected,actual[:-1],strict=True):
            if a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
                raise ValueError("modified "+name)
        if actual[-1].shape!=(len(expected[0]),4) or not np.all((0<=actual[-1])&(actual[-1]<=224)):
            raise ValueError("invalid advance")
        changed += int((actual[-1]>0).sum())
    info = dict(model=sha(MODEL),parent=sha(B.SOURCE),source=sha(SOURCE),builder=sha(__file__),
                unchanged=before._outputs,tests=i+1,positive=changed)
    (DEST/"build.json").write_text(json.dumps(info,indent=2))
    print(info)


if __name__=="__main__":
    main()
