"""Capture causal donor and microphone activations at streaming decision times."""
import json
import time
import sys
import numpy as np
from cuewise import Cuewise, runtime, _streaming
from cuewise._intent import residual
from model.room_program import WORK,FOLDER,read,solve,examples
from model.late_transfer import DEST as BASE, scorer, sha, window
from live_cases import conversations, recorded, key, rows
from room_dev import controls

DEST=WORK/"live"
ORDER=("pure","double","synthetic","partner","device","dry","echo")


def make():
    w=solve(*examples(read(),False),reg=.005)
    with (DEST/"room.npz").open("xb") as f:
        np.savez(f,**w)
    return w


def cases(name):
    if name in ("pure","double"):
        return (e for e in recorded("dev") if e.target==name)
    if name in ("echo","dry"):
        return (e for e in controls(rows("dev")) if e.source==name)
    return conversations("dev",(name,))


def decisions(ex,g,i,weights):
    start,stop=g.offsets[i:i+2]
    if g.index[i,0]!=ex.key or g.index[i,2]!=ex.target:
        raise ValueError("unaligned cases")
    clock=_streaming.Clock()
    for j in range(start,stop):
        if clock.samples+_streaming.FRAME>len(ex.mic)//2-ex.warm:
            break
        mic=g.mic[j].item()
        feature=g.x[j]
        near=_streaming.score(feature,weights)
        _,due=clock.advance(mic,near,active=True,observation=np.r_[mic,feature])
        if due is not None:
            end,onset,delay=due
            yield clock.samples,end,onset,delay,clock.history(end)


def capture(engine,donor,ex,end,delay):
    mic,ref=map(runtime.to_float,ex.window(end))
    result=engine._run(mic,ref,timed_overlap=delay==500)
    x=runtime.features(mic)
    active=(np.ptp(x[0,:,:498],axis=1).max()>=1e-5 and np.any(ref) and np.ptp(runtime.features(ref))>=1e-5)
    p,q=donor.run(None,{"chunk":window(residual(mic,ref)[-delay*16:])})
    compact=np.stack([p[0,:,2]+p[0,:,3],p[0,:,3],p[0,:,2],p[0,:,0]+p[0,:,1],p[0,:,4],q[0]])
    return (np.asarray([result[k].item() for k in ("barge_in","echo","backchannel","end_of_turn","will_continue",
            "sentence_complete","voice_activity")]+[active,bool(np.any(ref))],"f"),compact)


def run():
    DEST.mkdir(exist_ok=True)
    engine=Cuewise.load(BASE,threads=2)
    donor=scorer()
    groups=read()
    weights=make() if not (DEST/"room.npz").exists() else dict(np.load(DEST/"room.npz"))
    code=[__file__,_streaming.__file__,"python/cuewise/_intent.py","eval/live_cases.py","eval/room_dev.py",
          "training/model/room_program.py","training/model/late_transfer.py",str(DEST/"room.npz"),str(FOLDER/"dev.json")]
    meta=dict(code={p:sha(p) for p in code},base=sha(BASE),groups={})
    for name in sys.argv[1:] or ORDER:
        g=groups[name]
        out=DEST/(name+".npz")
        if out.exists():
            raise FileExistsError(out)
        data=[]
        before=time.perf_counter()
        for i,ex in enumerate(cases(name)):
            for at,end,onset,delay,hist in decisions(ex,g,i,weights):
                scores,z=capture(engine,donor,ex,end,delay)
                t=ex.onset or 0
                index=[i,at-t,onset-t,delay,int(g.holdout[i]),int(g.y[i])]
                u=np.array([_streaming.score(row[1:],weights) for row in hist])
                data.append((index,scores,z,hist[:,0],u))
        if i+1!=len(g.index):
            raise ValueError("event mismatch")
        idx,scores,z,mic,near=map(np.stack,zip(*data))
        with out.open("xb") as f:
            np.savez_compressed(f,index=idx,base=scores,intent=z,mic=mic,near=near)
        meta["groups"][name]=dict(sha=sha(out),cases=i+1,reads=len(idx))
        print(name,i+1,len(idx),round(time.perf_counter()-before,1),flush=True)
    with (DEST/("-".join(sys.argv[1:] or ["data"])+".json")).open("x") as f:
        json.dump(meta,f,indent=2)


if __name__=="__main__":
    run()
