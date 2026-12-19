"""Probe a regional turn donor on development calls. The donor stays offline."""
from pathlib import Path
from io import BytesIO
from collections import Counter
import gc
import json
import time
import sys
import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort
import soundfile as sf

from cuewise import runtime
from language_dev import NAMES, model, FOLDER
from regional_sources import DATA,WORK,PHONE,CODES,SOURCES,key,sha,verify,read
from phone_sources import directory,stream

DONOR=Path.home()/".cache/cuewise/outside/adimyth_indic-smart-turn/indic-smart-turn-tiny-fp32.onnx"
DONOR_SHA="4b46c144a7f290388087112934d685460a2afa0b767a5fa5e0a621b6313bd904"
SMART=Path.home()/".cache/cuewise/smart-turn-v3.2.onnx"
CACHE=WORK/"indic"
MAX_PER_LANGUAGE=1320


def teacher():
    if sha(DONOR)!=DONOR_SHA:
        raise ValueError("changed donor")
    m=onnx.load(DONOR,load_external_data=False)
    node,=[n for n in m.graph.node if "inner.classifier.0.weight" in n.input]
    pool=node.input[0]
    m.graph.output.append(h.make_tensor_value_info(pool,onnx.TensorProto.FLOAT,["batch",384]))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    opt.log_severity_level=3
    return ort.InferenceSession(m.SerializeToString(),opt,providers=["CPUExecutionProvider"])


def initial():
    out=CACHE/"transfer.npz"
    donor=teacher()
    smart=runtime.Cuewise.load(SMART,threads=2)
    results=[]
    items=read("indic-dev")
    with np.load(FOLDER/"indic.npz",allow_pickle=False) as f:
        labels=f["endpoint"]
        old=f["side"][0]
        valid=f["group"]=="dev"
    if len(labels)!=len(items):
        raise ValueError("activation mismatch")
    import hashlib
    t=time.time()
    for i,r in enumerate(items):
        if r["source_split"]!="train":
            raise ValueError("not training")
        p=DATA/"indic-dev"
        verify(p,r)
        x=sf.read(p/r["file"],dtype="float32")[0]
        feeds={"input_features":runtime.features(x)}
        a,b=donor.run(None,feeds)
        baseline=smart._session.run(None,feeds)[0]
        results.append((a.item(),b[0],baseline.item(),hashlib.sha256(x.tobytes()).hexdigest()))
        if len(results)%512==0:
            print("initial",len(results),round(time.time()-t,1),flush=True)
    score,pool,baseline,digest=map(np.stack,zip(*results))
    with np.load(FOLDER/"indic.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(digest,f["hash"])
    with out.open("xb") as f:
        np.savez_compressed(f,score=score,pool=pool,reference=baseline)
    with out.with_suffix(".json").open("x") as f:
        json.dump(dict(donor=sha(DONOR),reference=sha(SMART),features=sha(out),host=sha(FOLDER/"indic.npz"),
                       code=sha(__file__)),f,indent=2)
    for name,z in [("cuewise",old),("reference",baseline),("teacher",score)]:
        print(name,sum(valid),int(sum(valid&((z>=.5)==labels))),int(sum(valid&(labels==0)&(z>=.5))),
              int(sum(valid&(labels==1)&(z>=.5))),flush=True)


def extra(source,code,omit):
    selected=[]
    for j in range(source.num_row_groups):
        table=source.read_row_group(j,columns=["split","speaker_id","endpoint_bool","ambiguous"])
        for i,s in enumerate(table["split"].to_pylist()):
            if s!="train":
                continue
            v=table["speaker_id"][i].as_py()
            y=table["endpoint_bool"][i].as_py()
            if v is None or y is None or table["ambiguous"][i].as_py():
                continue
            person=key(code+"/"+str(v))
            if int(person[:6],16)%5==0:
                continue
            rank=key(f"{code}/{j}/{i}")
            if code+"-"+rank+".flac" in omit:
                continue
            selected.append((rank,j,i,person,int(y)))
    counts=Counter()
    chosen=[]
    for rank,j,i,person,y in sorted(selected):
        if counts[person]>=40:
            continue
        counts[person]+=1
        chosen.append((j,i,y,person))
        if len(chosen)>=MAX_PER_LANGUAGE:
            break
    for j in sorted({t[0] for t in chosen}):
        data=source.read_row_group(j,columns=["audio.bytes"])["audio"]
        for group,i,y,person in chosen:
            if j==group:
                a,sr=sf.read(BytesIO(data[i].as_py()["bytes"]),dtype="float32")
                if sr!=16000 or a.ndim!=1 or not len(a) or not np.isfinite(a).all():
                    raise ValueError("unexpected phone audio")
                yield a[-128000:],y,person


def speech_features(hidden,x):
    # Pool speech-bearing frames only. The same mask can be built in graph space.
    energy=x.max(1).reshape(1,400,2).max(2)
    mask=(energy>energy.max(1,keepdims=True)-.68).astype("f")
    weight=(mask/np.maximum(mask.sum(1,keepdims=True),1))[:,:,None]
    selected=hidden*weight
    ave=selected.sum(1)
    second=(selected*hidden).sum(1)
    return ave,np.sqrt(np.maximum(0,second-ave**2))


def sample_audio(net,donor,items,initial_data=False):
    import hashlib
    result=[]
    silence=runtime.features(np.zeros(0,"f"))
    for x,label,voice in items:
        feat=runtime.features(x)
        z=net.run([*NAMES,"end_of_turn","will_continue","sentence_complete","phone_line","noise","speaking_rate"],
                  {"input_features":feat,"agent_features":silence})
        extra=[a[0] for h in z[3:6] for a in speech_features(h,feat)]
        if initial_data:
            result.append([*extra,hashlib.sha256(x.tobytes()).hexdigest()])
        else:
            old=[a[0] for a in z[:3]]+[a[0] for h in z[3:len(NAMES)] for a in (h.mean(1),h.std(1))]
            score,pool=donor.run(None,{"input_features":feat})
            result.append([*old,*extra,pool[0],[v.item() for v in z[len(NAMES):]],score.item(),label,voice,
                           hashlib.sha256(x.tobytes()).hexdigest()])
    return list(map(np.stack,zip(*result)))


def expand():
    net=model()
    donor=teacher()
    source=read("indic-dev")
    omit={r["file"] for r in source}
    tree=directory("indic","built")
    from shutil import disk_usage
    for code in PHONE:
        path=CACHE/(code+".npz")
        if path.exists():
            continue
        if disk_usage(DATA).free<1600*1024**2:
            raise OSError("insufficient free space")
        t=time.time()
        meta=tree["built/"+code+".parquet"]
        items=extra(stream("indic",meta),code,omit)
        arrays=sample_audio(net,donor,items)
        del items
        gc.collect()
        data={f"x{i}":v.astype("f2") for i,v in enumerate(arrays[:19])}
        data.update(dict(zip(("pool","side","score","endpoint","voice","hash"),arrays[19:],strict=True)))
        if any(not np.isfinite(v).all() for k,v in data.items() if k not in ("voice","hash")):
            raise ValueError("nonfinite activation")
        with path.open("xb") as f:
            np.savez_compressed(f,**data)
        with path.with_suffix(".json").open("x") as f:
            json.dump(dict(donor=sha(DONOR),host=sha(FOLDER/"indic.npz"),features=sha(path),source=meta["lfs"]["oid"],
                           code=sha(__file__)),f,indent=2)
        print(code,len(data["voice"]),len(set(data["voice"])),round(time.time()-t,1),flush=True)


def masked():
    net=model()
    def source():
        for r in read("indic-dev"):
            if r["source_split"]!="train":
                raise ValueError("unexpected split")
            yield sf.read(DATA/"indic-dev"/r["file"],dtype="float32")[0],r["endpoint"],r["voice"]
    results=sample_audio(net,None,source(),True)
    with np.load(FOLDER/"indic.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(results[-1],f["hash"])
    with (CACHE/"masked.npz").open("xb") as f:
        np.savez_compressed(f,**{f"x{i+13}":z for i,z in enumerate(results[:-1])})
    print("captured speech statistics",flush=True)


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        {"initial":initial,"expand":expand,"masked":masked}[name]()
