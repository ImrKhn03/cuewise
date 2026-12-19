"""Raw graph numerical parity, at batch one and with mixed batches."""
from pathlib import Path
import json
import time
import numpy as np
import soundfile as sf
import onnx
import onnxruntime as ort

from cuewise import runtime
from model.live_fast import optimize
from model.late_transfer import DEST as BASE
from model.integrity import sha
from live_sources import DATA,WORK


def run(net,feed):
    return dict(zip((v.name for v in net.get_outputs()),net.run(None,feed)))


def session(m):
    options=ort.SessionOptions()
    options.intra_op_num_threads=3
    options.log_severity_level=3
    return ort.InferenceSession(m.SerializeToString(),options,providers=["CPUExecutionProvider"])


def windows(n):
    entries=json.loads((DATA/"fleurs-dev.json").read_text())["entries"]
    rng=np.random.default_rng(790)
    silence=runtime.features(np.zeros(0,"f"))
    def signal():
        f=DATA/"fleurs-dev"/rng.choice(entries)["file"]
        return sf.read(f,dtype="float32")[0]
    for i in range(n):
        x=signal()
        if i%3==0:
            x=x[-rng.integers(512,90000):]
        if i%23==0:
            x=x*0.
        if i%5==0:
            x=np.pad(x,(0,3200))
        mic=runtime.features(x)
        ref=silence if i%4<2 else runtime.features(signal())
        feeds={"input_features":mic,"agent_features":ref}
        if i%4==1:
            feeds.update(raw_echo_when_silent=np.asarray(False))
        if i%4==2:
            feeds["overlap_at_500ms"]=np.asarray(True)
        if i%4==3:
            feeds.update(overlap_at_800ms=np.asarray(True),
                         late_intent_pcm=runtime.window(x)[None,-16000:])
        if i%13==4:
            feeds.update(input_features=np.concatenate([mic,runtime.features(signal())]),
                         agent_features=np.concatenate([ref,runtime.features(signal())]))
        yield feeds


def main():
    parent=session(onnx.load(BASE))
    models=dict(packed=session(optimize(onnx.load(BASE),skip=False)),
                fused=session(optimize(onnx.load(BASE))),
                qk=session(optimize(onnx.load(BASE),strided=True)))
    errors={k:{} for k in models}
    correct={k:0 for k in models}
    record={}
    for i,feed in enumerate(windows(192)):
        raw=run(parent,feed)
        for k,m in models.items():
            v=run(m,feed)
            diffs={name:float(np.max(np.abs(p-v[name]))) for name,p in raw.items()}
            errors[k]={n:max(errors[k].get(n,0.),d) for n,d in diffs.items()}
            correct[k]+=int(max(diffs.values())==0.)
        if (i+1)%48==0:
            print(i+1,correct,{k:max(u.values()) for k,u in errors.items()},flush=True)
    record.update(code=sha(__file__),base=sha(BASE),pack=sha("training/model/live_fast.py"),correct=correct,
                  errors=errors,count=i+1,runtime=ort.__version__)
    with (WORK/"parity.json").open("x") as f:
        json.dump(record,f,indent=2)


if __name__=="__main__":
    main()
