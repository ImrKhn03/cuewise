"""Solve a spoken-digit readout from the frozen Full encoder. Never fit on probes."""
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from . import digit_frames as F
from .integrity import sha

WEIGHTS = F.ROOT/"projection.npz"
OUTPUT = "spoken_digit_score"


def read(part):
    path = F.ROOT/(part+".npz")
    if part not in ("fit","calibrate"):
        raise ValueError("development only")
    record = json.loads(path.with_suffix(".json").read_text())
    if record!=dict(features=sha(path),base=F.PARENT_SHA,code=sha(F.__file__),fixtures=sha(F.ROOT/"fixtures.json")):
        raise ValueError("different activation sources")
    with np.load(path) as z:
        return dict(z)


def solve(data,layers):
    # Standardize each channel on fitting frames only. All centering and
    # scaling are absorbed into the deployed affine projection.
    parts = [data["x"][:,:,i*384:(i+1)*384] for i in layers]
    x = np.concatenate(parts,axis=-1).reshape(-1,len(layers)*384).astype("d")
    y = data["y"].reshape(-1)
    languages = np.repeat(data["lang"],F.ROWS)
    w = np.zeros(len(y))
    for lang in np.unique(languages):
        for value,mass in [(-1,.12),(0,.43),(1,.45)]:
            mask = (languages==lang)&(y==value)
            w[mask] = mass/mask.sum()
    w /= w.sum()
    center = w@x
    x -= center
    scale = 1./np.maximum(.005,np.sqrt(w@(x*x)))
    x *= scale
    cov = (x.T*w)@x
    target = (y==1).astype("d")
    rhs = x.T@(w*target)
    for reg in (.03,.3,3.):
        a = np.linalg.solve(cov+reg*np.eye(len(center)),rhs)*scale
        b = w@target-center@a
        yield reg,a.astype("f"),np.float32(b)


def choose():
    train,val = [read(k) for k in ("fit","calibrate")]
    y = val["y"][:,6:18]
    # Charge any unmasked digit frame. Include words and silence separately.
    pos,neg = [(y==k).sum(1) for k in (1,0)]
    trials = []
    for layers in ((1,),(2,),(3,),(0,1,2,3)):
        x = np.concatenate([val["x"][:,:,k*384:(k+1)*384] for k in layers],axis=-1)
        for reg,a,b in solve(train,layers):
            z = x@a+b
            risk = np.lib.stride_tricks.sliding_window_view(z,4,axis=1).mean(-1).max(-1)
            best = None
            for threshold in np.arange(20,86,2)/100.:
                blocked = risk>=threshold
                missed = float(pos[~blocked].sum()/pos.sum())
                collateral = float(neg[blocked].sum()/neg.sum())
                # Limit indiscriminate muting. Prefer a sensitive detector.
                loss = 6*missed+collateral+3*max(0.,collateral-.4)
                spec = dict(layers=layers,ridge=reg,threshold=float(threshold),missed=missed,
                            collateral=collateral,loss=loss)
                if best is None or loss<best["loss"]:
                    best = spec
            trials.append((best,a,b))
            print(layers,reg,round(best["missed"],3),round(best["collateral"],3),flush=True)
    return min(trials,key=lambda t:t[0]["loss"])


def build(spec,a,b):
    model = F.base()
    g = model.graph
    taps = F.taps(model,spec["layers"])
    if a.shape!=(384*len(taps),) or not np.isfinite(a).all() or not np.isfinite(b):
        raise ValueError("invalid projection")
    # The original heads do not consume any of these tensors.
    features = taps[0]
    if len(taps)>1:
        features = "digits.features"
        g.node.append(h.make_node("Concat",taps,[features],axis=2))
    g.initializer.extend([nh.from_array(a[:,None],"digits.weight"),
                          nh.from_array(np.asarray(b,"f"),"digits.bias")])
    g.node.extend([h.make_node("MatMul",[features,"digits.weight"],["digits.raw"]),
                   h.make_node("Add",["digits.raw","digits.bias"],[OUTPUT])])
    g.output.append(h.make_tensor_value_info(OUTPUT,onnx.TensorProto.FLOAT,["batch",F.ROWS,1]))
    meta = {p.key:p.value for p in model.metadata_props}
    meta.update({"cuewise.experimental":"spoken-digits-synthetic-v1","cuewise.spoken_digits":"pcm16_240ms_v1",
                 "cuewise.digit_threshold":str(spec["threshold"])})
    h.set_model_props(model,meta)
    onnx.checker.check_model(model,full_check=True)
    return model


def run():
    spec,a,b = choose()
    model = build(spec,a,b)
    print(spec,flush=True)
    with WEIGHTS.open("xb") as f:
        np.savez(f,a=a,b=b)
    with F.MODEL.open("xb") as f:
        f.write(model.SerializeToString())
    record = dict(code=sha(__file__),encoder=sha(F.__file__),parent=sha(F.PARENT),graph=sha(F.MODEL),
                  weights=sha(WEIGHTS),settings=spec,fixtures=sha(F.ROOT/"fixtures.json"),
                  sources={p:sha(F.ROOT/(p+".npz")) for p in ("fit","calibrate")})
    with (F.ROOT/"build.json").open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
