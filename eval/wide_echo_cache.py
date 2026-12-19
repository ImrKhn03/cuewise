"""Extract the echo evidence from new *development* device IDs and paired callers."""
import json
import time

import numpy as np
import onnxruntime as ort

from cuewise import Cuewise, runtime, _echo, _echo_context
from model.integrity import sha
from model.regional import BASE
from wide_rooms import ROOM, ROOT, PARTS, pairs, records
from wide_sources import DATA, WORK, PLAN

FOLDER=WORK/"features/echo"
COLUMNS=("id","call","mode","lang","x","y","original","barge","active")
NAMES=tuple(i for part,i in PARTS if part=="fit")


def inputs(shard):
    if shard not in NAMES:
        raise ValueError("only development devices permitted")
    paths=(__file__,"eval/wide_rooms.py","eval/wide_sources.py","eval/live_cases.py",
           _echo.__file__,_echo_context.__file__,runtime.__file__,ROOT/("fit-"+str(shard)+".json"),
           DATA/"common-train.json",PLAN,ROOM,BASE)
    return {str(p):sha(p) for p in paths}


def capture(engine,shard):
    start=time.monotonic()
    rows=[]
    for i,(token,call,mode,lang,mic,added,ref) in enumerate(pairs("fit",shard)):
        y=runtime.to_float(ref)
        for j,wave in enumerate((mic,added)):
            a=runtime.to_float(wave)
            result=engine._run(a,y,late_overlap=True)
            x=np.concatenate([_echo.evidence(a,y),_echo_context.evidence(a,y)])
            rows.append((token,call,mode,lang,x,j==0,
                         result["echo"].item(),result["barge_in"].item(),bool(np.any(y))))
        if (i+1)%200==0:
            print(shard,i+1,round(time.monotonic()-start,1),flush=True)
    items=dict(zip(COLUMNS,map(np.stack,zip(*rows)),strict=True))
    if (not rows or items["x"].shape!=(len(rows),133) or not all(
            np.isfinite(items[k]).all() for k in ("x","original","barge"))):
        raise ValueError("incomplete evidence")
    return items


def build():
    FOLDER.mkdir(exist_ok=True,parents=True)
    ort.set_default_logger_severity(3)
    engine=Cuewise.load(BASE,threads=2)
    for n in NAMES:
        records("fit",n)
        path=FOLDER/f"{n}.npz"
        mark=path.with_suffix(".json")
        if mark.exists():
            info=json.loads(mark.read_text())
            if info["features"]!=sha(path) or info["inputs"]!=inputs(n):
                raise ValueError("changed acoustic fit")
            continue
        data=capture(engine,n)
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f,**data)
        path.with_suffix(".part").replace(path)
        info=dict(features=sha(path),inputs=inputs(n),devices=len(set(data["call"])),pairs=len(data["id"])//2)
        with mark.open("x") as f:
            json.dump(info,f)
        print("completed",n,info["devices"],info["pairs"],flush=True)


if __name__=="__main__":
    build()
