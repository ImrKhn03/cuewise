"""Extract activations for a direct language projection, on development audio only."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from cuewise import runtime
from model.integrity import sha
from model.late_transfer import DEST as BASE
from model.augment import landline
from model.full_skills import clips
from model.full_records import sample, records
from intent_screen import signals
from synthetic_voice import SCRIPTS
from live_sources import DATA, LANG, WORK

FOLDER=WORK/"language"
LOGITS="/language/language.6/Gemm_output_0"
NAMES=[LOGITS,"/ReduceSum_output_0","/language/language.2/Mul_1_output_0",
       "/encoder/layer_norm/LayerNormalization_output_0"]+[f"/encoder/layers.{i}/Add_1_output_0" for i in range(4)]


def model(threads=2):
    m=onnx.load(BASE)
    if list(LANG)!=next(p.value for p in m.metadata_props if p.key=="cuewise.languages").split(","):
        raise ValueError("language order changed")
    for i,n in enumerate(NAMES):
        shape=["batch",400,384] if i>=3 else ["batch",None]
        m.graph.output.append(onnx.helper.make_tensor_value_info(n,onnx.TensorProto.FLOAT,shape))
    opt=ort.SessionOptions()
    opt.log_severity_level=3
    opt.intra_op_num_threads=threads
    opt.inter_op_num_threads=1
    return ort.InferenceSession(m.SerializeToString(),opt,providers=["CPUExecutionProvider"])


def variants(x, seed, extra):
    rng=np.random.default_rng(seed)
    yield "long",x
    # Simulate 200 ms at pause and a short, occasionally band-limited query.
    yield "medium",np.pad(x[-48000:],(0,3200))
    if extra:
        n=int(rng.integers(19200,41000))
        start=int(rng.integers(0,max(1,len(x)-n)))
        short=x[start:start+n]
        if seed%3==0:
            short=landline(short)
        yield "short",np.pad(short,(0,int(rng.integers(0,4801))))


def source(name):
    if name=="protect":
        for code,group in (("eng","smart_turn"),("hin","smart_turn_hin")):
            rows=sample(records(group),224)
            if any(r["split"]!="val" for r in rows):
                raise ValueError("wrong partition")
            for audio,_,_ in clips(group,rows):
                yield code,"smart",audio
        for i,x in enumerate(signals()):
            yield SCRIPTS[i//2][0],"script",np.pad(x,(0,3200))
    elif name=="anchors":
        for code,group in (("eng","smart_turn"),("hin","smart_turn_hin")):
            rows=sample(records(group,"train"),384)
            if any(r["split"]!="train" for r in rows):
                raise ValueError("wrong partition")
            for audio,_,_ in clips(group,rows):
                yield code,"anchor",audio
    elif name in ("dev","calibrate"):
        f=DATA/("fleurs-"+name)
        index=json.loads(f.with_suffix(".json").read_text())
        seen=set()
        for e in index["entries"]:
            p=f/e["file"]
            if p.parent!=f or sha(p)!=e["sha"] or e["file"] in seen:
                raise ValueError("invalid FLEURS cache")
            seen.add(e["file"])
            x,sr=sf.read(p,dtype="float32")
            if sr!=16000 or x.ndim!=1:
                raise ValueError("invalid recording")
            for kind,a in variants(x,int(e["sha"][:10],16),name=="calibrate"):
                yield e["lang"],kind,a
    else:
        raise ValueError("not development data")


def readout(net,x,silence):
    result=net.run(NAMES,{"input_features":runtime.features(x),"agent_features":silence})
    feats=result[:3]+[v for layer in result[3:] for v in (layer.mean(1),layer.std(1))]
    return [a.reshape(-1) for a in feats]


def run(net,name):
    path=FOLDER/(name+".npz")
    if path.exists():
        raise FileExistsError(path)
    silence=runtime.features(np.zeros(0,"f"))
    split=[]
    labels=[]
    features=[]
    digests=[]
    import hashlib
    for code,kind,x in source(name):
        labels.append(list(LANG).index(code))
        split.append(kind)
        digests.append(hashlib.sha256(x.tobytes()).hexdigest())
        features.append(readout(net,x,silence))
        if len(split)%256==0:
            print(name,len(split),flush=True)
    data={f"x{i}":np.stack(v) for i,v in enumerate(zip(*features))}
    if any(not np.isfinite(a).all() for a in data.values()):
        raise ValueError("nonfinite features")
    with path.open("xb") as f:
        np.savez_compressed(f,y=labels,kind=split,hash=digests,**data)
    with path.with_suffix(".json").open("x") as f:
        json.dump(dict(base=sha(BASE),features=sha(path),rows=len(split),code=sha(__file__),names=NAMES),f,indent=2)
    print(name,len(labels),"old",np.sum(data["x0"].argmax(1)==labels),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=("protect","anchors","dev","calibrate"))
    FOLDER.mkdir(exist_ok=True)
    net=model()
    for name in p.parse_args().names:
        run(net,name)
