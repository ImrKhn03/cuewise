"""Embed the 160 ms speech detector and gate into the Full ONNX, leaving original outputs intact."""
import json
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh
from . import digit_temporal as T
from .integrity import sha

C,F = T.C,T.C.F
MODEL = T.ROOT/"cuewise-full.onnx"


def weights():
    spec = json.loads(T.WEIGHTS.with_suffix(".json").read_text())
    if (spec["code"]!=sha(T.__file__) or spec["capture"]!=sha(C.__file__) or spec["weights"]!=sha(T.WEIGHTS)
            or spec["parent"]!=sha(F.PARENT) or spec["sources"]!={k:sha(T.ROOT/(k+".npz")) for k in C.PARTS}):
        raise ValueError("unverified projection")
    with np.load(T.WEIGHTS) as w:
        return spec["settings"],w["a"],w["b"]


def assemble():
    spec,a,b = weights()
    model = F.base()
    g = model.graph
    taps = F.taps(model,spec["layers"])
    if (len(taps)*384*len(spec["fields"])!=a.size or not np.isfinite(a).all()
            or not np.isfinite(b) or not 0<spec["threshold"]<1):
        raise ValueError("invalid detector weights")

    def init(name,value):
        g.initializer.append(nh.from_array(np.asarray(value),name))
        return name

    def op(name,kind,*args,**attrs):
        g.node.append(h.make_node(kind,list(args),[name],**attrs))
        return name

    hidden = op("context.states","Concat",*taps,axis=2)
    parts = []
    edges = [(spec["lo"],spec["hi"])]
    if 2 in spec["fields"]:
        edges.extend(T.LOCAL)
    for i,(left,right) in enumerate(edges):
        key = f"context.band{i}"
        band = op(key,"Slice",hidden,init(key+".lo",[left]),init(key+".hi",[right]),"digits.time")
        mean = op(key+".mean","ReduceMean",band,axes=[1],keepdims=1)
        parts.append(mean)
        if not i and 1 in spec["fields"]:
            diff = op(key+".residual","Sub",band,mean)
            amp = op(key+".abs","Abs",diff)
            parts.append(op(key+".dev","ReduceMean",amp,axes=[1],keepdims=1))
    joined = op("context.vector","Concat",*parts,axis=2)
    flat = op("context.flat","Flatten",joined,axis=1)
    score = op("spoken_digit_score","Gemm",flat,init("context.weight",a[:,None]),init("context.bias",b.reshape(1)))
    g.input.append(h.make_tensor_value_info("privacy_pcm",onnx.TensorProto.INT32,["batch",C.STEP]))
    init("privacy_pcm",np.zeros((1,C.STEP),np.int32))
    gate = op("context.pass","Less",score,init("context.threshold",np.float32(spec["threshold"])))
    op("masked_pcm","Where",gate,"privacy_pcm",init("context.zero",np.int32(0)))
    g.output.extend([h.make_tensor_value_info(score,onnx.TensorProto.FLOAT,["batch",1]),
                     h.make_tensor_value_info("masked_pcm",onnx.TensorProto.INT32,["batch",C.STEP])])
    meta = {v.key:v.value for v in model.metadata_props}
    meta.update({"cuewise.experimental":"spoken-digits-synthetic-v2","cuewise.spoken_digits":"pcm16_160ms_v2",
                 "cuewise.masked_pcm":"digit_preview_160_v2","cuewise.digit_threshold":str(spec["threshold"])})
    h.set_model_props(model,meta)
    onnx.checker.check_model(model,full_check=True)
    return model


def build():
    model = assemble()
    net = F.session(model)
    val = C.read("calibrate")
    spec,a,b = weights()
    x = T.blocks(val["x"],spec["lo"],spec["hi"])
    ids = np.concatenate([np.arange(i*384,(i+1)*384) for i in spec["layers"]])
    flat = x[:,spec["fields"],:][:,:,ids].reshape(len(x),-1)
    expected = flat@a+b
    quiet = F.runtime.features(np.zeros(0,"f"))
    rng = np.random.default_rng(160)
    worst = 0.
    index = 0
    for _,pcm,_ in C.source("calibrate"):
        raw = pcm.astype("f")/32768
        for start in range(0,len(pcm),C.STEP):
            if index%7==0:
                stop = start+2*C.STEP
                clip = np.pad(raw[max(0,stop-128000):stop],(0,max(0,stop-len(raw))))
                candidate = rng.integers(-30000,30000,size=(1,C.STEP),dtype="i")
                z,out = net.run(["spoken_digit_score","masked_pcm"],dict(input_features=F.runtime.features(clip),
                                  agent_features=quiet,privacy_pcm=candidate))
                np.testing.assert_allclose(z.item(),expected[index],rtol=0,atol=.0001)
                worst = max(worst,abs(float(z.item()-expected[index])))
                np.testing.assert_array_equal(out,candidate if expected[index]<spec["threshold"] else 0)
            index+=1
    if index!=len(expected):
        raise ValueError("incomplete projection check")
    raw = model.SerializeToString()
    if MODEL.exists() and MODEL.read_bytes()!=raw:
        raise ValueError("cannot replace existing graph")
    if not MODEL.exists():
        with MODEL.open("xb") as f:
            f.write(raw)
    report = dict(graph=sha(MODEL),source=sha(__file__),parent=sha(F.PARENT),weights=sha(T.WEIGHTS),
                  checks=(index+6)//7,max_error=worst)
    print(report,flush=True)
    path = T.ROOT/"build.json"
    if not path.exists():
        with path.open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    build()
