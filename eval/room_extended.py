"""Additional disjoint room shards for fitting or checking the same playback projection."""
from collections import defaultdict
import json
import time
import numpy as np
import soundfile as sf
from cuewise import Cuewise, _echo
from cuewise.runtime import WINDOW, to_float
from model.late_transfer import DEST as BASE, sha
from live_cases import DATA, WORK, devices, manifest, key, pcm, rms, paths
from echo_dev import DEST

FIT=(1,2,3)
CHECK=(5,6,7)


def pairs(shard):
    if shard not in FIT+CHECK:
        raise ValueError("unsupported dwell")
    # Exclude the original development and reserved GUIDs. Resolve repeated
    # identifiers between new shards in favor of the earliest shard.
    exclude={d["id"] for k in ("dev","check",*(f"extra{i}" for i in FIT+CHECK if i<shard))
             for d in manifest("aec-"+k)}
    exclude={key(k) for k in exclude}
    part="extra"+str(shard)
    folder="fleurs-check" if shard in CHECK else "fleurs-calibrate"
    clips=list(paths(folder,manifest(folder)))
    order=np.random.default_rng(20261216+shard).permutation(len(clips))
    j=0
    for call,mode,y,x in devices(part):
        if call in exclude or not mode.startswith("farend"):
            continue
        for end in range(3*16000,len(x)+1,16000):
            ref=y[max(0,end-WINDOW):end]
            far=x[max(0,end-WINDOW):end]
            if rms(ref[-16000:])<max(.0003,.4*rms(y)) or rms(far[-16000:])<max(.0003,.4*rms(x)):
                continue
            rng=np.random.default_rng(int(key(call+mode+str(end)),16))
            i=order[j%len(order)]
            j+=1
            voice=sf.read(clips[i],dtype="float32")[0]
            stop=np.arange(16000,len(voice)+1,1600)
            powers=np.array([min(rms(voice[k-5120:k-2560]),rms(voice[k-2560:k])) for k in stop])
            t=rng.choice(stop[powers>=np.percentile(powers,60)])
            voice=voice[max(0,t-len(far)):t]
            level=rms(far[-16000:])*10**(rng.uniform(-6,12)/20)
            clean=voice*min(level/max(1e-6,rms(voice[-16000:])),50.)
            a=np.pad(clean,(len(far)-len(clean),0))
            norm=max(1.,np.abs(far+a).max()*1.02,np.abs(far).max()*1.02)
            yield call,mode,clips[i].name[:3],pcm(far/norm),pcm((far+a)/norm),pcm(ref)


def collect():
    model=Cuewise.load(BASE,threads=2)
    for shard in FIT:
        t=time.time()
        path=DEST/("extra"+str(shard)+".npz")
        if path.exists():
            continue
        data=[]
        for call,mode,language,a,b,r in pairs(shard):
            ref=to_float(r)
            for k,mic in enumerate((a,b)):
                x=to_float(mic)
                z=_echo.evidence(x,ref)
                old=model._run(x,ref,late_overlap=True)
                data.append((call,"agent_alone" if k==0 else "double_talk",z,1-k,
                             old["echo"].item(),old["barge_in"].item(),True))
        calls,kinds,x,y,e,b,a=map(np.stack,zip(*data))
        with path.open("xb") as f:
            np.savez_compressed(f,call=calls,kind=kinds,x=x,y=y,echo=e,barge=b,active=a)
        code=[__file__,_echo.__file__,"eval/live_cases.py",str(DATA/("aec-extra"+str(shard)+".json")),
              str(DATA/"fleurs-calibrate.json")]
        with path.with_suffix(".json").open("x") as f:
            json.dump(dict(code={p:sha(p) for p in code},features=sha(path),rows=len(data),base=sha(BASE)),f,indent=2)
        print(shard,len(data),len(set(calls)),np.sum(e.reshape(-1,2)>=.5,0),round(time.time()-t,1),flush=True)


if __name__=="__main__":
    collect()
