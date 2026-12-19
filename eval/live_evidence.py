"""Re-use causal read instants to audit independent waveform and intent edits on development audio."""
import json
import time
import numpy as np
from cuewise import _echo, Cuewise, runtime
from cuewise._intent import residual
from live_dev import cases, DEST as LIVE
from late_cases import mix, EARLY
from late_replay import load
from model.late_transfer import DEST as BASE, sha, scorer, window
from model.echo_program import FOLDER


def playback():
    meta=json.loads((LIVE/"data.json").read_text())
    if meta["base"]!=sha(BASE) or any(sha(p)!=s for p,s in meta["code"].items()):
        raise ValueError("changed activations")
    for name in meta["groups"]:
        out=FOLDER/("live-"+name+".npz")
        if out.exists():
            continue
        with np.load(LIVE/(name+".npz")) as f:
            index=f["index"]
            base=f["base"]
        j=0
        data=[]
        for i,ex in enumerate(cases(name)):
            while j<len(index) and index[j,0]==i:
                _,_,start,ms,_,y=index[j]
                end=(ex.onset or 0)+start+ms*16
                mic,ref=map(runtime.to_float,ex.window(end))
                if bool(np.any(ref))!=bool(base[j,8]):
                    raise ValueError("changed reference")
                data.append(_echo.evidence(mic,ref))
                j+=1
        if j!=len(index):
            raise ValueError("lost cases")
        with out.open("xb") as f:
            np.savez_compressed(f,x=np.stack(data),active=base[:,8]>0,echo=base[:,1],base=sha(LIVE/(name+".npz")))
        print(name,len(data),flush=True)


def timed():
    _,rows=load()
    engine=Cuewise.load(BASE,threads=2)
    donor=scorer()
    for name in ("synthetic","partner"):
        out=FOLDER/("timed-"+name+".npz")
        if out.exists():
            continue
        data=[]
        t=time.time()
        for i,r in enumerate(rows):
            a,b,y=mix(r,name)
            for delay,end in ((500,EARLY),(800,len(a))):
                x=a[end-128000:end]
                ref=b[end-128000:end]
                result=engine._run(x,ref,timed_overlap=delay==500,late_overlap=delay==800)
                p,q=donor.run(None,{"chunk":window(residual(x,ref)[-delay*16:])})
                curves=np.stack([p[0,:,2]+p[0,:,3],p[0,:,3],p[0,:,2],p[0,:,0]+p[0,:,1],p[0,:,4],q[0]])
                data.append((_echo.evidence(x,ref),bool(np.any(ref)),result["echo"].item(),
                             result["barge_in"].item(),y,delay,curves))
        with out.open("xb") as f:
            np.savez_compressed(f,**dict(zip(("x","active","echo","barge","y","delay","curves"),map(np.stack,zip(*data)))))
        print(name,len(data),round(time.time()-t,1),flush=True)


if __name__=="__main__":
    playback()
    timed()
    files=[__file__,"eval/late_cases.py",_echo.__file__,"python/cuewise/_intent.py",str(BASE),str(LIVE/"data.json")]
    with (FOLDER/"development.json").open("x") as f:
        json.dump(dict(code={p:sha(p) for p in files},activations={p.name:sha(p) for p in FOLDER.glob("*-*.npz")}),f,indent=2)
