"""Compute language evidence once per eligible training clip. Excludes all released and new evaluation rows."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import time

import numpy as np
import soundfile as sf
import onnx
import onnxruntime as ort

from cuewise import runtime
from language_dev import NAMES, BASE, FOLDER, model
from model.integrity import sha
from regional_sources import CODES, DATA as ORIGINAL, verify
from wide_sources import WORK, PLAN, DATA, LOCATIONS, COMMON, digest, asset, PINS
from token_probe import outside

DEST=WORK/"features"
PROVIDED="hin ben mar tam tel kan guj mal pan ori asm urd nep eng".split()


def donor_features(x):
    # The last reflected edge is different from padding to 8 s and then slicing.
    from cuewise._whisper_features import _power_spectrogram, _HANN_WINDOW, _MEL_FILTERS
    n=min(64000,len(x))
    src=np.pad(x[:n],(0,64000-n))
    power=_power_spectrogram(src,_HANN_WINDOW,400,160)
    mel=np.log10(np.maximum(1e-10,_MEL_FILTERS.T@power[:,:400]))
    return ((np.maximum(mel,mel.max()-8.)+4.)/4.).astype("f")[None], np.array([max(1,n//320)],np.int64)


def pool_teacher():
    g=onnx.load(asset("indic"))
    # The quantized final linear transform consumes an unquantized 512-dimensional utterance representation.
    init={t.name:onnx.numpy_helper.to_array(t) for t in g.graph.initializer}
    key="m.head.weight_Transposed"
    q=init[key+"_quantized"].astype("f")
    weight=(q-init[key+"_zero_point"])*init[key+"_scale"]
    bias=init["m.head.bias"]
    if weight.shape!=(512,14) or bias.shape!=(14,):
        raise ValueError("unrecognized donor")
    prev={k:node for node in g.graph.node for k in node.output}
    affine,=[node for node in g.graph.node if key+"_quantized" in node.input]
    dyn=prev[affine.input[0]]
    if dyn.op_type!="DynamicQuantizeLinear":
        raise ValueError("unrecognized donor head")
    pool=dyn.input[0]
    g.graph.output.append(onnx.helper.make_tensor_value_info(pool,onnx.TensorProto.FLOAT,["batch",512]))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    opt.log_severity_level=3
    net=ort.InferenceSession(g.SerializeToString(),opt,providers=["CPUExecutionProvider"])
    return net,weight,bias


def teacher():
    net,w,b=pool_teacher()
    folder=ORIGINAL/"indic-dev"
    rows=json.loads(folder.with_suffix(".json").read_text())["entries"]
    host=FOLDER/"indic.npz"
    with np.load(host) as f:
        hashes=f["hash"]
        y=f["y"]
        valid=f["group"]=="dev"
    scores=[]
    pools=[]
    t=time.monotonic()
    for i,r in enumerate(rows):
        verify(folder,r)
        if r["source_split"]!="train" or r["lang"]!=list(CODES)[y[i]]:
            raise ValueError("unexpected training row")
        x,sr=sf.read(folder/r["file"],dtype="float32")
        if sr!=16000 or digest(x.tobytes())!=hashes[i]:
            raise ValueError("teacher audio mismatch")
        z,n=donor_features(x)
        logits,pool=net.run(None,{"input_features":z,"n_frames":n})
        scores.append(logits[0])
        pools.append(pool[0])
        if (i+1)%256==0:
            print(i+1,"teacher",round(time.monotonic()-t,1),flush=True)
    scores=np.stack(scores)
    pools=np.stack(pools)
    if len(scores)!=len(y) or not np.isfinite(scores).all() or not np.isfinite(pools).all():
        raise ValueError("invalid teacher capture")
    repro=pools@w+b
    ids=np.array([list(CODES).index(k) for k in PROVIDED])
    print("matched",sum(scores.argmax(1)==repro.argmax(1)),"of",len(scores),
          "development",int(sum((ids[scores.argmax(1)]==y)&valid)),int(sum(valid)))
    if (scores.argmax(1)==repro.argmax(1)).mean()<.97:
        raise ValueError("inconsistent teacher projection")
    path=DEST/"indic-teacher.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,logits=scores,pools=pools,weight=w,bias=b,ids=ids)
    with path.with_suffix(".json").open("x") as f:
        json.dump(dict(host=sha(host),graph=sha(asset("indic")),plan=sha(PLAN),code=sha(__file__),
                       file=sha(path),source=PINS["indic"]),f,indent=2)


def split(rows):
    """Hold entire training speaker folders out within each language. Singleton groups stay in fitting."""
    voices=sorted({r["speaker_group"] for r in rows})
    rng=np.random.default_rng(20261217)
    valid=set(rng.permutation(voices)[:round(len(voices)*.2)])
    return set(voices)-valid,valid


def capture(net,items,threads,code,extra=False):
    folder=DATA/"common-train"
    silent=runtime.features(np.zeros(0,"f"))
    train,dev=split(items)
    index=[]
    values=[]
    for r in items:
        if r["lang"]!=code:
            raise ValueError("unexpected code")
        verify(folder,r)
        a,sr=sf.read(folder/r["file"],dtype="int16")
        if sr!=16000 or digest(a.astype("<i2",copy=False).tobytes())!=r["pcm"]:
            raise ValueError("unexpected clip")
        x=a.astype("f")/32768.
        if r["speaker_group"] in dev:
            group="dev"
        elif r["speaker_group"] in train:
            group="calibrate"
        else:
            raise ValueError("speaker not assigned")
        # Fixed augmentation fractions, no held-out labels. Include a short leading-silence view.
        if extra:
            from model.augment import landline
            rng=np.random.default_rng(int(r["pcm"][:16],16))
            if len(x)<32000 or rng.uniform()>.65:
                continue
            m=int(rng.integers(19200,48001))
            x=x[-m:]
            if rng.uniform()<.4:
                x=landline(x)
            x=np.pad(x,(0,3200))
        feed={"input_features":runtime.features(x),"agent_features":silent}
        out=net.run(NAMES,feed)
        features=out[:3]+[z for layer in out[3:] for z in (layer.mean(1),layer.std(1))]
        values.append([v[0].astype("f2") for v in features])
        index.append((list(CODES).index(code),group,r["speaker_group"],r["pcm"],
                      digest(x.tobytes()),len(x)))
    data=dict(zip(("y","group","voice","pcm","hash","length"),map(np.stack,zip(*index)),strict=True))
    for i,cols in enumerate(zip(*values)):
        z=np.stack(cols)
        if not np.isfinite(z).all():
            raise ValueError("invalid activation")
        data["x"+str(i)]=z
    return data


def common(threads,extra=False):
    manifest=DATA/"common-train.json"
    meta=json.loads(manifest.read_text())
    if (tuple(meta["source"])!=COMMON or meta["part"]!="train" or meta["plan"]!=sha(PLAN)
            or meta["code"]!=sha("eval/wide_sources.py")):
        raise ValueError("unknown source")
    parent=sha(BASE)
    net=model(threads)
    rows=defaultdict(list)
    for r in meta["entries"]:
        rows[r["lang"]].append(r)
    if set(rows)!=set(LOCATIONS.values()):
        raise ValueError("incomplete language set")
    t=time.monotonic()
    collection=DEST/("augmented" if extra else "common")
    collection.mkdir(exist_ok=True)
    for code,items in rows.items():
        path=collection/(code+".npz")
        conf=path.with_suffix(".json")
        if conf.exists():
            record=json.loads(conf.read_text())
            if record["features"]!=sha(path) or record["code"]!=sha(__file__) or record["host"]!=parent:
                raise ValueError("changed activation")
            continue
        data=capture(net,items,threads,code,extra)
        with path.open("xb") as f:
            np.savez_compressed(f,**data)
        record=dict(features=sha(path),plan=sha(PLAN),code=sha(__file__),host=parent,
                    manifest=sha(manifest),n=len(data["y"]),group=code,short=extra)
        with conf.open("x") as f:
            json.dump(record,f,indent=2)
        print(code,len(items),len(data["y"]),sum(data["group"]=="dev"),round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["teacher","common","augmented"])
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    DEST.mkdir(exist_ok=True)
    if args.task=="teacher":
        teacher()
    else:
        common(args.threads,args.task=="augmented")
