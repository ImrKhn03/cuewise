"""Counterfactual room controls. An identical recorded loopback with and without a caller."""
import json
import math
import time
import numpy as np
import soundfile as sf
from cuewise import Cuewise, _streaming as st, _acoustics as dsp
from cuewise.runtime import to_float, WINDOW
from model.late_transfer import DEST as BASE, sha
from live_cases import DATA, WORK, devices, manifest, paths, key, pcm, rms
from late_cases import pcm as encode


def matched(part):
    # Independent read-speech excerpts are added to genuine far-end-only recordings.
    folder="fleurs-"+part
    items=manifest(folder)
    perm=np.random.default_rng(781).permutation(len(items))
    clips=list(paths(folder,items))
    j=0
    for call,mode,y,x in devices(part):
        if not mode.startswith("farend"):
            continue
        for end in range(3*16000,len(x)+1,16000):
            ref=y[max(0,end-WINDOW):end]
            far=x[max(0,end-WINDOW):end]
            if rms(ref[-16000:]) < max(.0003,.4*rms(y)) or rms(far[-16000:]) < max(.0003,.4*rms(x)):
                continue
            rng=np.random.default_rng(int(key(call+mode+str(end)),16))
            idx=perm[j%len(perm)]
            j+=1
            voice=sf.read(clips[idx],dtype="float32")[0]
            # Choose a region with speech throughout the last 320 ms.
            n=min(len(far),len(voice))
            stop=np.arange(16000,len(voice)+1,1600)
            powers=np.array([min(rms(voice[k-5120:k-2560]),rms(voice[k-2560:k])) for k in stop])
            t=rng.choice(stop[powers>=np.percentile(powers,60)])
            voice=voice[max(0,t-n):t]
            level=rms(far[-16000:])*10**(rng.uniform(-6,12)/20)
            clean=voice*min(level/max(1e-6,rms(voice[-16000:])),50.)
            # Equal gain on both inputs to the microphone to avoid saturation.
            a=np.pad(clean,(len(far)-len(clean),0))
            norm=max(1.,np.abs(far+a).max()*1.02,np.abs(far).max()*1.02)
            yield (call,mode,items[idx]["lang"],pcm(far/norm),pcm((far+a)/norm),pcm(ref))


def history(model,weights,mic,ref):
    room=dsp.Room()
    N=st.FRAME*2
    # Retain one second of observations and one second of adaptation.
    result=[]
    for stop in range(len(mic)-63*N,len(mic)+1,N):
        x,y=[a[max(0,stop-2*dsp.RING):stop] for a in (mic,ref)]
        z=room.observe(x,y)
        if stop>len(mic)-st.TAIL*N:
            result.append(np.r_[model.voice_activity(x),z])
    return np.array(result,"f")


def run():
    model=Cuewise.load(BASE,threads=2)
    folder=WORK/"live"
    weights=dict(np.load(folder/"room.npz"))
    index=[]
    values=[]
    before=time.time()
    for i,(call,mode,lang,a,b,ref) in enumerate(matched("dev")):
        for target,mic in enumerate([a,b]):
            hist=history(model,weights,mic,ref)
            u=np.array([st.score(h[1:],weights) for h in hist])
            result=model._run(to_float(mic),to_float(ref),late_overlap=True)
            stats=[result[k].item() for k in ("barge_in","echo","voice_activity")]
            values.append((stats,hist[:,0],u))
            index.append([call,mode,lang,target])
        if (i+1)%100==0:
            print(i+1,round(time.time()-before,1),flush=True)
    features,mic,near=map(np.stack,zip(*values))
    path=folder/"contrast.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,index=index,base=features,mic=mic,near=near)
    with path.with_suffix(".json").open("x") as f:
        json.dump(dict(rows=len(index),base=sha(BASE),weights=sha(folder/"room.npz"),code=sha(__file__),
                  live_cases=sha("eval/live_cases.py"),features=sha(path)),f,indent=2)
    print("contrast",len(index),np.sum(features[:,1].reshape(-1,2)>=.5,0),flush=True)


if __name__=="__main__":
    run()
