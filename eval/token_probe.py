"""Compare transferred decoder evidence and standalone teachers on development speech only."""
from collections import defaultdict
import argparse
import json
import time
import numpy as np
import onnxruntime as ort
import soundfile as sf
from cuewise import runtime
from cuewise.languages import aliases
from regional_sources import CODES,PHONE,DATA,verify
from language_dev import model,NAMES
from model import token_transfer as TT
from wide_sources import WORK, asset


def dev_audio(n):
    groups=defaultdict(list)
    for group in ("fleurs-dev","regional-dev","indic-dev"):
        manifest=json.loads((DATA/(group+".json")).read_text())
        for row in manifest["entries"]:
            if row.get("subset","dev")!="dev":
                continue
            if group=="indic-dev" and int(row["voice"][:6],16)%5!=0:
                continue
            groups[group,row["lang"]].append(row)
    for i in range(n):
        for (name,code),items in groups.items():
            if i>=len(items):
                continue
            row=items[i]
            verify(DATA/name,row)
            x,sr=sf.read(DATA/name/row["file"],dtype="float32")
            if sr!=16000:
                raise ValueError("expected 16kHz")
            if name=="indic-dev":
                yield "phone",code,x
            else:
                yield "whole",code,x
                yield "short",code,np.pad(x[-48000:],(0,3200))


def outside(name):
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    options.log_severity_level=3
    return ort.InferenceSession(str(asset(name)),options,providers=["CPUExecutionProvider"])


def indian(indic,x):
    # First four seconds, post-padded to four seconds. Add a longer zero tail
    # only to reuse the existing feature extractor. The donor mask excludes pad.
    y=np.pad(x[:64000],(0,max(0,64000-len(x))))
    feat=runtime.compute_whisper_log_mel_features(y,do_normalize=False)[:,:400].copy()
    return indic.run(None,{"input_features":feat[None],"n_frames":np.array([min(200,max(1,len(x)//320))],np.int64)})[0][0]


def silero_scores(net,x):
    values=net.run(None,{"input":x[-128000:][None]})[0][0]
    if values.shape!=(95,) or not np.isfinite(values).all():
        raise ValueError("unexpected language output")
    return values


def silero_index():
    labels=json.loads((WORK/"donors/silero/labels.json").read_text())
    table=aliases(CODES)
    keys=[table.get(r["code"]) for r in labels]
    return np.array([list(CODES).index(k) if k else -1 for k in keys])


def probe(n):
    w=TT.read()
    main=model(1)
    silero=outside("silero")
    ids=silero_index()
    indic=outside("indic")
    india="hin ben mar tam tel kan guj mal pan ori asm urd nep eng".split()
    silence=runtime.features(np.zeros(0,"f"))
    scores=defaultdict(lambda:defaultdict(list))
    timings=defaultdict(list)
    for i,(kind,code,x) in enumerate(dev_audio(n)):
        truth=list(CODES).index(code)
        tally=scores[kind]
        start=time.perf_counter()
        feed={"input_features":runtime.features(x),"agent_features":silence}
        old,state,last=main.run([NAMES[0],NAMES[3],NAMES[-1]],feed)
        timings["host"].append(1000*(time.perf_counter()-start))
        tally["previous23"].append(int(old.argmax()==truth))
        for name,s in (("token",state),("original_norm",TT.norm(last,w,"encoder"))):
            start=time.perf_counter()
            token,_,_=TT.step(w,s)
            if name=="token":
                timings[name].append(1000*(time.perf_counter()-start))
            tally[name].append(int(w["lang_index"][token.argmax()]==truth))
        start=time.perf_counter()
        raw=silero_scores(silero,x)
        timings["silero"].append(1000*(time.perf_counter()-start))
        tally["silero"].append(int(ids[np.where(ids>=0,raw,-1.e9).argmax()]==truth))
        if code in india:
            start=time.perf_counter()
            p=indian(indic,x)
            timings["indic"].append(1000*(time.perf_counter()-start))
            tally["indic_only"].append(int(india[int(p.argmax())]==code))
        if (i+1)%100==0:
            print(i+1,flush=True)
    result={k:{n:[sum(v),len(v)] for n,v in scores[k].items()} for k in scores}
    print(json.dumps(result,indent=1))
    print("nonisolated time", {k:float(np.median(v)) for k,v in timings.items()})
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=2)
    probe(p.parse_args().n)
