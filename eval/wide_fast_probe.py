"""Check exact parity before quoting any latency result for a proposed rewrite."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
from live_parity import run,windows
from live_lock import MODEL,EXPECTED
from model.integrity import sha
from model.wide_fast import optimize
from wide_sources import WORK


def setup(changes,n):
    m=onnx.load(MODEL,load_external_data=False)
    if changes!="original":
        m=optimize(m,changes.split("+"))
    so=ort.SessionOptions()
    so.intra_op_num_threads=n
    so.inter_op_num_threads=1
    so.log_severity_level=3
    session=ort.InferenceSession(m.SerializeToString(),so,providers=["CPUExecutionProvider"])
    # Some packed kernels accept the graph at load time and fail on the first CPU call.
    run(session,next(inputs(1)))
    return session


def inputs(n):
    rng=np.random.default_rng(20261217)
    for i,f in enumerate(windows(n)):
        if i%4>=2 and f["agent_features"].shape[0]==1:
            f.update(wave_request=np.array(True),echo_pcm_features=rng.uniform(-1,1,(1,133)).astype("f"),
                     intent_request=np.asarray(True))
            if i%8>=4:
                f.update(live_request=np.array(True),live_history=rng.uniform(0,1,(32,34)).astype("f"))
        if i%7==5:
            f["indic_request"]=np.asarray(True)
        yield f


def compare(variants,n,threads):
    errors={}
    models={}
    records={}
    for name in variants:
        try:
            models[name]=setup(name,threads)
        except Exception as e:
            errors[name]=str(e)[:400]
            print("rejected",name,errors[name],flush=True)
    if "original" not in models:
        raise ValueError("missing baseline")
    measured={k:[] for k in models}
    for i,f in enumerate(inputs(n)):
        order=list(models)
        order=order[i%len(order):]+order[:i%len(order)]
        values={}
        for k in order:
            t=time.monotonic()
            values[k]=run(models[k],f)
            elapsed=1000*(time.monotonic()-t)
            if i>=3 and f["input_features"].shape[0]==1:
                measured[k].append(elapsed)
        old=values["original"]
        if len(old)!=11:
            raise ValueError("missing head")
        for k,row in values.items():
            diff={key:float(abs(v-old[key]).max()) for key,v in row.items() if not np.array_equal(v,old[key])}
            if diff:
                prev=records.setdefault(k,dict(windows=0,maximum={},changes={}))
                prev["windows"]+=1
                for key,mag in diff.items():
                    prev["maximum"][key]=max(mag,prev["maximum"].get(key,0))
                    prev["changes"][key]=prev["changes"].get(key,0)+1
        if (i+1)%24==0:
            print("windows",i+1,flush=True)
    metrics={k:dict(p50=float(np.median(ms)),p95=float(np.percentile(ms,95)),avg=float(np.mean(ms)))
             for k,ms in measured.items() if ms}
    for k,v in metrics.items():
        print(k,round(v["p50"],3),round(v["p95"],3),round(v["avg"],3),
              "mismatched",records.get(k,{}).get("windows",0),flush=True)
    return dict(windows=n,threads=threads,graph=sha(MODEL),script=sha(__file__),builder=sha("training/model/wide_fast.py"),
                metrics=metrics,errors=errors,mismatch=records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=24)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--variants",nargs="+",default=["dense","value","mha","packed"])
    p.add_argument("--name")
    args=p.parse_args()
    if sha(MODEL)!=EXPECTED[MODEL] or args.n<4:
        raise ValueError("unrecognized graph or too few windows")
    rec=compare(["original",*args.variants],args.n,args.threads)
    if args.name:
        with (WORK/"explore"/(args.name+".json")).open("x") as f:
            json.dump(rec,f,indent=2,allow_nan=False)
