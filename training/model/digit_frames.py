"""Capture only local synthetic speech for the experimental spoken-digit projection."""
from pathlib import Path
import json
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh

from cuewise import runtime
from digit_audio import ROOT,load
from .integrity import sha

PARENT = ROOT.parent / "paired-development/cuewise-full.onnx"
PARENT_SHA = "6b7f0f226971747c34da1d5653281cbc6d40e59c86c897eb189b2aa3461adbf1"
LAYERS = [f"/encoder/layers.{i}/final_layer_norm/LayerNormalization_output_0" for i in (1,2,3)]
LAYERS.append("/encoder/layer_norm/LayerNormalization_output_0")
FRAME = 320
STEP = 12*FRAME
CONTEXT = 2*STEP
ROWS = 30
MODEL = ROOT/"cuewise-full.onnx"


def fixtures(part,repeat=0):
    rng = np.random.default_rng(dict(fit=169,calibrate=307,probe=601)[part]+repeat)
    sources = {}
    for row,x in load(part):
        sources.setdefault((row["lang"],row["voice"]),[[],[]])[row["positive"]].append(x)
    for (lang,voice),(words,numbers) in sources.items():
        rng.shuffle(words)
        rng.shuffle(numbers)
        if len(words)!=len(numbers):
            raise ValueError("unbalanced speech")
        for start in range(0,len(words),2):
            # Alternate which class comes first across tapes. Keep all
            # transformed versions of a clip in its original partition.
            audio,labels = [],[]
            leading = int(rng.integers(320,4200))
            audio.append(np.zeros(leading))
            labels.append(np.full(leading,-1,"i1"))
            first = int(rng.integers(2))
            for i in (start,start+1):
                for digit in (first,1-first):
                    segment = (numbers if digit else words)[i].astype("f")
                    audio.append(segment*rng.uniform(.35,.9))
                    labels.append(np.full(len(segment),digit,"i1"))
                    gap = int(rng.integers(0,2500))
                    audio.append(np.zeros(gap))
                    labels.append(np.full(gap,-1,"i1"))
            x = np.concatenate(audio)
            x += rng.normal(0, (2.,75.,15.)[repeat%3],len(x))
            yield lang,np.clip(np.rint(x),-32768,32767).astype("<i2"),np.concatenate(labels)


def base():
    if sha(PARENT)!=PARENT_SHA:
        raise ValueError("unexpected model")
    return onnx.load(PARENT)


def taps(model, layers):
    graph = model.graph
    graph.initializer.extend([nh.from_array(np.array([n],"int64"),"digits."+key)
                              for key,n in (("start",400-ROWS),("end",400),("time",1))])
    names = []
    for i in layers:
        name = "digits.layer"+str(i)
        graph.node.append(h.make_node("Slice",[LAYERS[i],"digits.start","digits.end","digits.time"],[name]))
        names.append(name)
    return names


def session(model,threads=4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(),opts,providers=["CPUExecutionProvider"])


def capture(net,names,part):
    silent = runtime.features(np.zeros(0,"f"))
    states,truth,sources,items = [],[],[],[]
    idx = 0
    for repeat in range(2 if part=="fit" else 1):
        for lang,x,y in fixtures(part,repeat):
            raw = x.astype("f")/32768
            for start in range(0,len(x),STEP):
                stop = start+CONTEXT
                clip = raw[max(0,stop-128000):stop]
                clip = np.pad(clip,(0,max(0,stop-len(raw))))
                f = {"input_features":runtime.features(clip),"agent_features":silent}
                states.append(np.concatenate(net.run(names,f),axis=-1)[0])
                pos = stop + np.arange(-ROWS,0)*FRAME
                label = np.where((pos>=0)&(pos<len(y)),y[np.clip(pos,0,len(y)-1)],-1)
                truth.append(label)
                sources.append(lang)
                items.append(idx)
            idx += 1
            if idx%10==0:
                print(part,idx,len(states),flush=True)
    out = ROOT/(part+".npz")
    with out.open("xb") as f:
        np.savez(f,x=np.stack(states),y=np.stack(truth),lang=sources,item=items)
    rec = dict(features=sha(out),base=PARENT_SHA,code=sha(__file__),fixtures=sha(ROOT/"fixtures.json"))
    with out.with_suffix(".json").open("x") as f:
        json.dump(rec,f,indent=2)
    print(part,len(states),flush=True)


if __name__=="__main__":
    model = base()
    names = taps(model,range(len(LAYERS)))
    model.graph.output.extend(h.make_tensor_value_info(n,onnx.TensorProto.FLOAT,["batch",ROWS,384]) for n in names)
    net = session(model)
    for part in ("fit","calibrate"):
        capture(net,names,part)
