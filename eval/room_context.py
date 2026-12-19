"""Acoustic calibration, with early feedback-only history and partial caller overlaps."""
import json
import time
import numpy as np
import soundfile as sf

from cuewise import _echo, _echo_context, Cuewise, runtime
from model.late_transfer import DEST as BASE
from model.integrity import sha
from model.echo_program import FOLDER as SOURCE
from live_cases import devices, key, manifest, pcm, rms, DATA, WORK
from echo_dev import simulated, real
from live_dev import cases, DEST as LIVE
from regional_sources import read,verify
from late_cases import mix, EARLY
from late_replay import load

DEST = WORK / "context"


def mixtures():
    # Fit only on the three independent real recording shards. No voices
    # from the phone development partition or the confirmation partitions.
    voices = [r for r in read("indic-dev") if r["source_split"]=="train" and int(r["voice"][:6],16)%5]
    rng = np.random.default_rng(71245)
    rng.shuffle(voices)
    seen={key(v["id"]) for k in ("dev","check") for v in manifest("aec-"+k)}
    count=0
    for shard in ("extra1","extra2","extra3"):
        for call,mode,y,x in devices(shard):
            if call in seen or not mode.startswith("farend"):
                continue
            for t in range(48000,len(x)+1,16000):
                a,b=[v[max(0,t-128000):t] for v in (x,y)]
                if min(rms(a[-16000:])/max(.00075,rms(x)),rms(b[-16000:])/max(.00075,rms(y)))<.4:
                    continue
                for _ in range(len(voices)):
                    v=voices[count%len(voices)]
                    count+=1
                    folder=DATA/"indic-dev"
                    verify(folder,v)
                    own=sf.read(folder/v["file"],dtype="float32")[0]
                    stops=np.arange(6400,len(own)+1,800)
                    power=np.array([min(rms(own[i-4800:i-2400]),rms(own[i-2400:i])) for i in stops])
                    if len(stops)>0 and np.max(power)>.001:
                        j=rng.choice(stops[power>=max(.0008,np.percentile(power,75))])
                        break
                else:
                    raise ValueError("could not find a speaker")
                duration=int(rng.choice([.28,.45,.76,1.3,2.,4.,8.],p=[.08,.1,.1,.17,.2,.15,.2])*16000)
                near=own[max(0,j-min(len(a),duration)):j].copy()
                near[:160]*=np.linspace(0.,1.,160,dtype="f")
                strength=rms(a[-16000:])*10**(rng.uniform(-8.,10.)/20.)
                near*=min(65.,strength/max(1.e-7,rms(near[-16000:])))
                both=a.copy()
                both[-len(near):]+=near
                norm=max(1.,np.max(np.abs(a))*1.02,np.max(np.abs(both))*1.02)
                ref=runtime.to_float(pcm(b))
                for v,k in ((a,True),(both,False)):
                    yield call,"agent_alone" if k else "double_talk",runtime.to_float(pcm(v/norm)),ref,k
        seen.update(key(v["id"]) for v in manifest("aec-"+shard))


def diagnostic(name):
    if name in ("val","history","room","train","real"):
        it=real() if name=="real" else simulated(name)
        for _,_,x,y,_ in it:
            yield x,y
    elif name.startswith("timed-"):
        _,rows=load()
        for r in rows:
            a,b,_=mix(r,name.removeprefix("timed-"))
            for pos in (EARLY,len(a)):
                yield a[pos-128000:pos],b[pos-128000:pos]
    elif name.startswith("live-"):
        tag=name.removeprefix("live-")
        with np.load(LIVE/(tag+".npz")) as f:
            index=f["index"]
        j=0
        for i,ex in enumerate(cases(tag)):
            while j<len(index) and index[j,0]==i:
                _,_,start,ms,_,_=index[j]
                yield tuple(map(runtime.to_float,ex.window((ex.onset or 0)+start+ms*16)))
                j+=1
    else:
        raise ValueError(name)


def run():
    DEST.mkdir(exist_ok=True)
    files=[__file__,_echo.__file__,_echo_context.__file__,"eval/live_cases.py","eval/echo_dev.py",
           "eval/late_cases.py","eval/room_pairs.py",str(BASE),str(DATA/"indic-dev.json")]
    for name in ("train","val","real","history","room","live-synthetic","live-partner","live-device",
                 "live-dry","live-pure","live-echo","live-double","timed-synthetic","timed-partner","field"):
        path=DEST/(name+".npz")
        if path.exists():
            continue
        t=time.time()
        if name=="field":
            model=Cuewise.load(BASE,threads=2)
            data=[]
            for i,(call,kind,x,y,label) in enumerate(mixtures()):
                out=model._run(x,y,late_overlap=True)
                data.append((call,kind,_echo.evidence(x,y),_echo_context.evidence(x,y),label,
                             out["echo"].item(),out["barge_in"].item(),True))
                if (i+1)%500==0:
                    print(name,i+1,round(time.time()-t,1),flush=True)
            keys=("call","kind","x","extra","y","echo","barge","active")
            values=dict(zip(keys,map(np.stack,zip(*data)),strict=True))
            extra=[str(DATA/("aec-extra"+str(i)+".json")) for i in (1,2,3)]
        else:
            baseline=SOURCE/path.name
            with np.load(baseline) as f:
                original=f["x"]
            extra=[str(baseline)]
            data=[]
            for i,(x,y) in enumerate(diagnostic(name)):
                if i%31==0:
                    np.testing.assert_array_equal(original[i],_echo.evidence(x,y))
                data.append(_echo_context.evidence(x,y))
            if len(data)!=len(original):
                raise ValueError("missing observations")
            values={"extra":np.stack(data)}
        if not np.isfinite(values["extra"]).all():
            raise ValueError("invalid context")
        with path.open("xb") as f:
            np.savez_compressed(f,**values)
        with path.with_suffix(".json").open("x") as f:
            json.dump(dict(code={p:sha(p) for p in files+extra},features=sha(path)),f,indent=2)
        print(name,len(data),round(time.time()-t,1),flush=True)


if __name__=="__main__":
    run()
