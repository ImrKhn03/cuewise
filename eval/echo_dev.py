"""Development of a waveform echo projection on paired recordings and simulations."""
import json
import time
import numpy as np
from cuewise import Cuewise, _echo
from cuewise.runtime import to_float
from model.duplex_features import datasets
from model.full_records import ROOT,sample,records
from model.full_skills import clips
from model.integrity import sha
from model.late_transfer import DEST as BASE
from model.pack_full import WORK as PRIOR
from prepare_duplex import Silero
from prepare_derived import echo_rows
from live_sources import WORK
from live_cases import key, pcm
from room_pairs import matched
from late_replay import load

DEST=WORK/"waveform"


def simulated(name):
    if name=="history":
        rows=json.loads((PRIOR/"rooms.json").read_text())
    elif name=="room":
        data,_=load()
        sessions=sorted({r["session"] for r in data})
        rows=[]
        vad=Silero()
        for s in sessions:
            group=[r for r in data if r["session"]==s and r["decision_time"]>8.5]
            rows+=echo_rows(group,[],ROOT,vad,dict(agent_alone=12,double_talk=0,caller_alone=0))
    elif name in ("train","val"):
        rows=datasets(name)["echo"]
    else:
        raise ValueError(name)
    for r,(mic,ref,y) in zip(rows,clips("echo",rows),strict=True):
        if name=="room" and not y:
            continue
        yield key(r["session"]),r["kind"],mic,ref,y


def real():
    for call,mode,lang,far,both,ref in matched("dev"):
        for mic,k,y in [(far,"agent_alone",1.),(both,"double_talk",0.)]:
            yield call,k,to_float(mic),to_float(ref),y


def run():
    DEST.mkdir(exist_ok=True)
    model=Cuewise.load(BASE,threads=2)
    code=[__file__,_echo.__file__,"eval/room_pairs.py","eval/live_cases.py","training/model/full_skills.py",
          "training/model/echo_data.py","training/prepare_derived.py"]
    for name in ("real","train","val","history","room"):
        path=DEST/(name+".npz")
        if path.exists():
            continue
        rows=real() if name=="real" else simulated(name)
        t=time.time()
        data=[]
        for i,(call,kind,mic,ref,y) in enumerate(rows):
            z=_echo.evidence(mic,ref)
            old=model._run(mic,ref,late_overlap=True)
            active=bool(np.any(ref[-128000:]))
            data.append((call,kind,z,y,old["echo"].item(),old["barge_in"].item(),active))
            if (i+1)%500==0:
                print(name,i+1,round(time.time()-t,1),flush=True)
        calls,kinds,x,y,e,b,a=map(np.stack,zip(*data))
        if not np.isfinite(x).all():
            raise ValueError("invalid evidence")
        with path.open("xb") as f:
            np.savez_compressed(f,call=calls,kind=kinds,x=x,y=y,echo=e,barge=b,active=a)
        with path.with_suffix(".json").open("x") as f:
            json.dump(dict(base=sha(BASE),code={p:sha(p) for p in code},features=sha(path),rows=len(data)),f,indent=2)
        print(name,len(data),int(y.sum()),np.sum((e>=.5)&(y==1)),np.sum((e>=.5)&(y==0)),round(time.time()-t,1),flush=True)


if __name__=="__main__":
    run()
