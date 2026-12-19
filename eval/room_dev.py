"""Development observations for the playback detector. No confirmation calls."""
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
from cuewise import Cuewise, _acoustics, vad
from model.late_transfer import DEST as BASE
from model.integrity import sha
from model.data import read_window
from model.full_records import ROOT
from prepare_derived import partner
from live_cases import (WORK, DATA, RATE, conversations, recorded, key, rows, pcm,
                        Trial, PACKET, MODES, PRE, POST, mix, length)


def observations(ex, model):
    detector=model.vad()
    room=_acoustics.Room()
    x=y=bytes(2*_acoustics.RING)
    values=[]
    for a,b in ex.packets():
        x,y=(x+a)[-2*_acoustics.RING:],(y+b)[-2*_acoustics.RING:]
        z=room.observe(x,y)
        event=detector.push(a,b)
        p=event["microphone_probability"]
        v=0. if p>=.35 and vad.playback_match(detector.history,detector.reference,room_guard=True) else p
        values.append(np.r_[event["at_ms"],p,event["probability"],v,z])
    return np.array(values,"f")


def controls(chunk):
    """Playback with no caller, and actual tracks without extra loopback."""
    for r in chunk:
        t=round(r["onset"]*RATE)
        if t<PRE or t+POST>min(length(p) for p in (r["audio_path"],partner(r["audio_path"]))):
            continue
        id_=key(r["id"])
        seed=int(id_,16)
        lead=int(np.random.default_rng(seed).integers(16000,28801))
        x,y=[read_window(ROOT/p,(t-PRE)/RATE,(t+POST)/RATE) for p in (r["audio_path"],partner(r["audio_path"]))]
        mode="partner" if seed%2 else "synthetic"
        zero=x.copy()
        zero[-(lead+POST):]=0
        m,p,_=mix(id_,zero,lead,mode,"dev",y)
        # Independent, fixed attenuation of the far-end path.
        gain=10**(np.random.default_rng(seed^375).uniform(-.1,1.1))
        echo=pcm(np.frombuffer(m,dtype="<i2").astype("f")*gain/32768)
        yield Trial(id_,key(r["session"]),"en","echo", "pure",None,echo,p,PRE-lead)
        yield Trial(id_,key(r["session"]),"en","dry","take" if r["overlap_class"]=="barge_in" else "ack",
                    lead,pcm(x),p,PRE-lead)


def run():
    model=Cuewise.load(BASE,threads=1)
    chunk=rows("dev")
    labels={key(r["id"]):r["offset_s"]*1000 for r in chunk}
    groups=defaultdict(list)
    for ex in recorded("dev"):
        groups[ex.target].append(ex)
    for ex in conversations("dev"):
        groups[ex.source].append(ex)
    for ex in controls(chunk):
        groups[ex.source].append(ex)
    folder=WORK/"room"
    folder.mkdir(exist_ok=True)
    meta={"code":{p:sha(p) for p in ("eval/live_cases.py","eval/room_dev.py","python/cuewise/_acoustics.py",
           "python/cuewise/vad.py","training/data/full_v096_val/val.jsonl",str(DATA/"aec-dev.json"))},
          "base":sha(BASE),"sources":{}}
    for name,items in groups.items():
        path=folder/(name+".npz")
        t=time.perf_counter()
        vals=[]
        index=[]
        for ex in items:
            a=observations(ex,model)
            index.append((ex.key,ex.call,ex.target,ex.room,ex.onset or 0,labels.get(ex.key,0),len(a)))
            vals.append(a)
        with path.open("xb") as f:
            np.savez_compressed(f,index=np.array(index),values=np.concatenate(vals))
        meta["sources"][name]=sha(path)
        print(name,len(index),sum(map(len,vals)),round(time.perf_counter()-t,2),flush=True)
    with (folder/"dev.json").open("x") as f:
        json.dump(meta,f,indent=2)


if __name__=="__main__":
    run()
