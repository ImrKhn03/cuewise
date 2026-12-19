"""Read the copied Pipecat GRU's causal representation at the same development instants."""
import json
import time
import numpy as np
import onnxruntime as ort
from onnx import helper as h, TensorProto as T
from cuewise import runtime
from cuewise._intent import residual
from model.late_transfer import dual, sha, window
from model.live_program import ANCHORS, VALID, FOLDER, WORK, load
from model.room_echo import additional
from live_dev import cases
from live_anchors import source, trial
from late_cases import mix, EARLY
import late_replay

DEST=WORK/"intent"
GRU="/gru/Transpose_1_output_0"
EARLIER="/gru/Squeeze_output_0"


def encoder():
    m=dual()
    m.graph.output.extend([h.make_tensor_value_info(GRU,T.FLOAT,[1,50,192]),
                           h.make_tensor_value_info(EARLIER,T.FLOAT,[50,1,192])])
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    return ort.InferenceSession(m.SerializeToString(),options,providers=["CPUExecutionProvider"])


def observe(net,x,y,delay,expected):
    p,q,b,a=net.run(None,{"chunk":window(residual(x,y)[-16*delay:])})
    actual=np.stack([p[0,:,2]+p[0,:,3],p[0,:,3],p[0,:,2],p[0,:,0]+p[0,:,1],p[0,:,4],q[0]])
    if np.max(abs(actual-expected))>.00001:
        raise ValueError("different onset, mixture or intent")
    # One row per causal read. No downstream weights need individual speaker embeddings.
    h=b[0]
    return np.asarray([h[-1],h[-6:].mean(0),h[-15:].mean(0),h[-25:].mean(0),
                       a[-6:,0].mean(0),a[-20:,0].mean(0)],np.float16)


def playback(net,name):
    load(name)
    with np.load(FOLDER/(name+".npz")) as f:
        index=f["index"]
        curves=f["intent"]
        ids=f["cases"][:,0] if name in ANCHORS else None
    stream=(trial(r) for r in source(name)) if name in ANCHORS else cases(name)
    i=j=0
    for i,ex in enumerate(stream):
        if ids is not None and ids[i]!=ex.key:
            raise ValueError("changed trial order")
        while j<len(index) and index[j,0]==i:
            _,_,start,ms,_,_=index[j]
            end=(ex.onset or 0)+start+ms*16
            x,y=map(runtime.to_float,ex.window(end))
            yield observe(net,x,y,ms,curves[j])
            j+=1
    if j!=len(index):
        raise ValueError("missing cases")


def timed(net,name):
    _,rows=late_replay.load()
    name=name.removeprefix("timed-")
    _,info=additional("timed-"+name)
    for i,r in enumerate(rows):
        a,b,y=mix(r,name)
        for j,(delay,end) in enumerate(((500,EARLY),(800,len(a)))):
            yield observe(net,a[end-128000:end],b[end-128000:end],delay,info["curves"][2*i+j])


def run():
    DEST.mkdir(exist_ok=True)
    code=[__file__,"eval/live_anchors.py","eval/live_dev.py","eval/live_cases.py","eval/late_cases.py",
          "training/model/late_transfer.py","python/cuewise/_intent.py"]
    model=encoder()
    for name in (*ANCHORS,*VALID,"timed-synthetic","timed-partner","double"):
        path=DEST/(name+".npz")
        if path.exists():
            continue
        t=time.time()
        fn=timed if name.startswith("timed-") else playback
        fpath=(WORK/"waveform" if fn==timed else FOLDER)/path.name
        arr=np.stack(list(fn(model,name)))
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite GRU")
        with path.open("xb") as f:
            np.savez_compressed(f,h=arr)
        with path.with_suffix(".json").open("x") as f:
            json.dump(dict(code={str(p):sha(p) for p in code+[fpath]},features=sha(path)),f,indent=2)
        print(name,len(arr),round(time.time()-t,1),flush=True)


if __name__=="__main__":
    run()
