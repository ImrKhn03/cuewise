"""Capture the embedded moving-room features on development recordings only."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from cuewise import runtime,_echo
from model import wide_motion as M,wide_echo as W,fixed_program as F
from model.integrity import sha
from wide_rooms import pairs
from wide_sources import WORK, PLAN

DEST=WORK/"features"/"motion"
SOURCES=("eval/room_context.py","eval/live_cases.py","eval/fixed_reads.py","eval/wide_rooms.py",
         "eval/late_cases.py","eval/echo_dev.py","python/cuewise/_whisper_features.py")
NAMES=("train","field",*W.CHECK)
LIVE=tuple("live-"+k for k in F.T.VALID)
FIXED=tuple("fixed-"+name+"-"+mode for name in F.DEV for mode in F.MODES)+("fixed-play-room",)


def keys(k):
    if k not in NAMES+LIVE+FIXED:
        raise ValueError("unknown development set")
    if k in FIXED:
        base=F.FOLDER/("dev-"+k.removeprefix("fixed-")+".npz")
    elif k.startswith("device"):
        base=W.FOLDER/(k.removeprefix("device")+".npz")
    else:
        base=W.C.CONTEXT/(k+".npz")
    return {str(p):sha(p) for p in (Path(__file__).resolve(),Path(M.__file__).resolve(),*SOURCES,PLAN,base,
                                    base.with_suffix(".json"),_echo.__file__,runtime.__file__)}


def raw(k):
    from room_context import mixtures,diagnostic
    if k=="field":
        for call,kind,x,y,label in mixtures():
            yield x,y
    elif k.startswith("device"):
        for token,call,mode,lang,mic,both,ref in pairs("fit",int(k[6:])):
            for a in (mic,both):
                yield runtime.to_float(a),runtime.to_float(ref)
    elif k.startswith("fixed-"):
        from fixed_reads import groups,load,complete,examples
        _,name,mode=k.split("-")
        rows=load()[1] if name=="hive" else groups()[name]
        if name!="play":
            rows=[r for r in rows if complete(r)]
        for a,b,y in examples(rows,mode):
            for end in (len(a)-4800,len(a)):
                yield a[max(0,end-128000):end],b[max(0,end-128000):end]
    else:
        yield from diagnostic(k)


def read(k,original):
    path=DEST/(k+".npz")
    obj=json.loads(path.with_suffix(".json").read_text())
    if obj["weights"]!=sha(path) or obj["inputs"]!=keys(k):
        raise ValueError("changed motion features "+k)
    with np.load(path,allow_pickle=False) as f:
        v=f["x"]
        import hashlib
        if (v.shape!=(len(original.x),M.WIDTH) or not np.isfinite(v).all()
                or f["original"].item()!=hashlib.sha256(original.x.tobytes()).hexdigest()):
            raise ValueError("changed mel evidence")
    return v


def build(part):
    import hashlib
    start=time.monotonic()
    net=M.session()
    DEST.mkdir(parents=True,exist_ok=True)
    if part=="rooms":
        data=W.batch()
    elif part=="live":
        data={k:W.C.read(k) for k in LIVE}
    elif part=="fixed":
        data={"fixed-"+k:v[1] for k,v in F.groups().items()}
    else:
        raise ValueError("unexpected data")
    for k,original in data.items():
        path=DEST/(k+".npz")
        meta=path.with_suffix(".json")
        if meta.exists():
            read(k,original)
            continue
        values=[]
        for j,(x,y) in enumerate(raw(k)):
            if j%13==0:
                np.testing.assert_allclose(_echo.evidence(x,y),original.x[j,:66],rtol=1.e-5,atol=1.e-6)
            v=M.features(net,runtime.features(x),runtime.features(y))
            values.append(v)
            if (j+1)%500==0:
                print(k,j+1,len(original.x),round(time.monotonic()-start,1),flush=True)
        if len(values)!=len(original.x):
            raise ValueError("unmatched captures "+k)
        a=np.stack(values)
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f,x=a,original=hashlib.sha256(original.x.tobytes()).hexdigest())
        path.with_suffix(".part").replace(path)
        with meta.open("x") as f:
            json.dump(dict(weights=sha(path),inputs=keys(k)),f)
        np.testing.assert_array_equal(a,read(k,original))
        print("ready",k,len(a),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("rooms","live","fixed"))
    build(p.parse_args().part)
