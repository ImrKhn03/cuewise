"""Gather playback evidence on training-split calls. No backbone optimization."""
from pathlib import Path
import json
import time
import numpy as np
from cuewise import Cuewise, _streaming as st, _acoustics as dsp
from model.late_transfer import DEST as BASE, scorer, sha
from model.full_records import records, ROOT, sample
from model.integrity import dataset_key
from model.overlap_cache import eligible
from prepare_derived import partner
from model.data import read_window
from live_cases import key, length, RATE, PRE, POST, Trial, mix, pcm
from live_dev import DEST, capture

SIZE={"floor_dense":1400,"open_yap_floor":1150,"otospeech_280h":2000}


def source(name):
    rows=eligible(records(name,"train"))
    def fit(r):
        onset=round(r["onset"]*RATE)
        return (r["split"]=="train" and onset>=PRE and
                min(length(r["audio_path"]),length(partner(r["audio_path"])))>=onset+POST)
    chosen=[r for r in sample(rows,len(rows)) if fit(r)][:SIZE[name]]
    if len(chosen)<SIZE[name]:
        raise ValueError("incomplete source")
    return chosen


def trial(r):
    t=round(r["onset"]*RATE)
    id_=key(r["id"])
    rng=np.random.default_rng(int(id_,16))
    lead=int(rng.integers(16000,28801))
    x,y=[read_window(ROOT/p,(t-PRE)/RATE,(t+POST)/RATE) for p in (r["audio_path"],partner(r["audio_path"]))]
    mode=rng.choice(["synthetic","partner","device","dry"],p=[.35,.25,.25,.15])
    mic,ref,room=mix(id_,x,lead,mode if mode!="dry" else "synthetic","dev",y)
    if mode=="dry":
        mic=pcm(x)
    return Trial(id_,key(r["session"]),"en",mode,"take" if r["overlap_class"]=="barge_in" else "ack",
                 lead,mic,ref,PRE-lead,room)


def detections(ex,engine,w):
    clock=st.Clock()
    room=dsp.Room()
    x=y=bytes(2*dsp.RING)
    for a,b in ex.packets():
        if len(a)<2*st.FRAME:
            break
        x,y=(x+a)[-2*dsp.RING:],(y+b)[-2*dsp.RING:]
        z=room.observe(x,y)
        p=engine.voice_activity(x)
        near=st.score(z,w)
        _,due=clock.advance(p,near,active=True,observation=np.r_[p,z])
        if due is not None:
            end,onset,delay=due
            yield clock.samples,end,onset,delay,clock.history(end)


def run():
    engine=Cuewise.load(BASE,threads=2)
    donor=scorer()
    weights=dict(np.load(DEST/"room.npz"))
    code=[__file__,st.__file__,dsp.__file__,"python/cuewise/_intent.py","eval/live_cases.py","eval/live_dev.py",
          "training/model/late_transfer.py",str(DEST/"room.npz")]
    for name in SIZE:
        path=DEST/(name+".npz")
        if path.exists():
            print("already captured",name,flush=True)
            continue
        chunk=source(name)
        meta=dict(code={p:sha(p) for p in code},base=sha(BASE),source=dataset_key(chunk,ROOT,paired=True))
        data=[]
        t=time.time()
        cases=[]
        for i,r in enumerate(chunk):
            ex=trial(r)
            cases.append((ex.key,ex.call,ex.source,ex.target))
            for at,end,onset,ms,hist in detections(ex,engine,weights):
                scores,z=capture(engine,donor,ex,end,ms)
                idx=[i,at-ex.onset,onset-ex.onset,ms,int(int(ex.call,16)%5==0),int(ex.target=="take")]
                u=np.array([st.score(row[1:],weights) for row in hist])
                data.append((idx,scores,z,hist[:,0],u))
            if (i+1)%250==0:
                print(name,i+1,len(data),round(time.time()-t,1),flush=True)
        idx,scores,z,mic,near=map(np.stack,zip(*data))
        with path.open("xb") as f:
            np.savez_compressed(f,index=idx,base=scores,intent=z,mic=mic,near=near,cases=cases)
        meta.update(features=sha(path),trials=len(chunk),reads=len(idx))
        with path.with_suffix(".json").open("x") as f:
            json.dump(meta,f,indent=2)
        print(name,len(chunk),len(idx),round(time.time()-t,1),flush=True)


if __name__=="__main__":
    run()
