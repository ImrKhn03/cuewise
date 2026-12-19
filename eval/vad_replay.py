"""Replay sequential PCM packets. Use an independent set of speakers and offline teacher targets."""
import argparse
import json
import time

import numpy as np
from cuewise import Cuewise, vad
from model.activity import WORK, ROOT, RATE, streams, stats, Silero, SILERO, read_window, noise
from model.integrity import sha, dataset_key
from voice_check import trimmed, mixtures, OUT, SCRIPTS, VOICES


def pcm16(x):
    return np.clip(np.rint(32768*x),-32768,32767).astype("<i2").tobytes()


def replay(cw,x,latency=None,reference=None):
    stream=cw.vad()
    audio=pcm16(x)
    agent=pcm16(reference) if reference is not None else None
    p, events = [], []
    for i in range(0,len(audio)-1023,1024):
        before=time.perf_counter()
        frame=stream.push(audio[i:i+1024],agent[i:i+1024] if agent is not None else None)
        if latency is not None:
            latency.append((time.perf_counter()-before)*1000)
        p.append(frame["probability"])
        if frame["event"]:
            events.append((frame["event"],frame["at_ms"]))
    return np.asarray(p),events


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=("val","check"),default="val")
    parser.add_argument("--model",default=str(WORK/"probe.onnx"))
    args=parser.parse_args()
    dst=WORK/("vad-"+args.split+".json")
    if dst.exists():
        raise FileExistsError(dst)
    info=json.loads((WORK/"activity.json").read_text())
    rows=streams(args.split)
    if info["teacher"]!=sha(SILERO) or dataset_key(rows,ROOT)!=info["inputs"][args.split]:
        raise ValueError("different input")
    teacher=Silero()
    cw=Cuewise.load(args.model,threads=1)
    report=dict(code=sha(__file__),runtime=sha(vad.__file__),model=sha(args.model),inputs=info["inputs"][args.split],
                calls=len({r["session"] for r in rows}),tracks=len(rows),packet_ms=32)
    rng=np.random.default_rng(650)
    clean,noisy,quiet,truth,latency=[],[],[],[],[]
    for i,row in enumerate(rows):
        x=read_window(ROOT/row["audio_path"],25.,65.)
        y=teacher.probabilities(x)
        p,_=replay(cw,x,latency)
        q,_=replay(cw,noise(x,rng,(10.,10.)))
        low,_=replay(cw,x*.1)
        quiet.extend(low)
        clean.extend(p)
        noisy.extend(q)
        truth.extend(y)
        if (i+1)%4==0:
            print(i+1,stats(np.asarray(clean),np.asarray(truth)),flush=True)
    report["original"]=stats(np.asarray(clean),np.asarray(truth))
    report["noise10"]=stats(np.asarray(noisy),np.asarray(truth))
    report["quiet20"]=stats(np.asarray(quiet),np.asarray(truth))
    report["packet_ms_p50_p95"]=np.percentile(latency,[50,95]).tolist()
    controls = dict(silence=np.zeros(RATE*10),white=rng.normal(0,.03,RATE*10),
                    hum=.03*np.sin(np.arange(RATE*10)*2*np.pi*60/RATE))
    report["negative"]={}
    for name,x in controls.items():
        p,events=replay(cw,x)
        report["negative"][name]=dict(frames=len(p),positive=int((p>=.5).sum()),events=len(events))
    clips={(v,i):trimmed(OUT/"elevenlabs"/f"{v}-{i}.wav") for v in range(len(VOICES)) for i in range(len(SCRIPTS))}
    tests={}
    for (v,i),x in clips.items():
        language,kind,_=SCRIPTS[i]
        group=tests.setdefault(language,dict(n=0,start=0,end=0,short_ack=0,ack_start=0,first_ms=[]))
        _,events=replay(cw,np.pad(x,(0,16000)))
        group["n"]+=1
        group["start"]+=int(bool(events))
        group["end"]+=int(bool(events) and events[-1][0]=="speech_end")
        if events:
            group["first_ms"].append(events[0][1])
        if kind=="ack":
            group["short_ack"]+=1
            group["ack_start"]+=int(bool(events))
    report["scripted"]=tests
    echoes=[]
    matched={}
    for kind,mic,ref in mixtures(clips):
        _,events=replay(cw,mic,reference=ref)
        start=[t for event,t in events if event=="speech_start"]
        group=matched.setdefault(kind,dict(n=0,triggers=0,early=0))
        group["n"]+=1
        group["triggers"]+=int(bool(start))
        if kind!="playback_only":
            group["early"]+=int(bool(start) and start[0]<len(ref)/16-800)
        if kind=="playback_only":
            _,events=replay(cw,mic)
            echoes.append(bool(events))
    report["echo_only"]=dict(n=len(echoes),triggers=sum(echoes))
    report["paired"]=matched
    with dst.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(report,flush=True)


if __name__=="__main__":
    main()
