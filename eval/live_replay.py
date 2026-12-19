"""Paired playback replay. The per-call stream receives only PCM and the playback flag."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import onnxruntime as ort

from cuewise import Cuewise
from live_lock import MODEL, PARENT, DEST, verify
from live_trials import SETS, trials
from model.integrity import sha

PROTECTED = ("end_of_turn", "will_continue", "noise", "phone_line", "speaking_rate",
             "sentence_complete", "voice_activity")
DETECTORS = {"parent": "legacy", "full": "adaptive"}


def models(threads=2):
    ort.set_default_logger_severity(3)
    result = {k: Cuewise.load(p,threads=threads) for k,p in (("parent",PARENT),("full",MODEL))}
    if any(m.policy.barge_threshold!=.5 or m.policy.echo_threshold!=.5 for m in result.values()):
        raise ValueError("unexpected policy")
    return result


def playback(engine,detector,mic,ref,warm):
    """No label-derived state or timing. Keep processing to measure VAD activity after a stop."""
    s=engine.live(detector=detector)
    if warm:
        s.prime(mic[:2*warm],ref[:2*warm])
    starts=[]
    decisions=[]
    seen=False
    start=time.perf_counter()
    for i in range(2*warm,len(mic),1024):
        for r in s.push(mic[i:i+1024],ref[i:i+1024],agent_speaking=True):
            if r["event"]=="speech_start":
                starts.append(r["at_ms"]-64)
            if "cue" not in r:
                continue
            q=r["cue"]
            t=r["audio_end_ms"]
            if seen or t!=r["onset_ms"]+r["read_ms"] or not 0<=r["at_ms"]-t<32:
                raise ValueError("invalid scheduling")
            seen=r["action"]=="interrupt"
            decisions.append(dict(start=r["onset_ms"],at=r["at_ms"],ms=r["read_ms"],stop=seen,
                                  p=q["barge_in"],echo=q["echo"],compute=q["inference_ms"]))
    return dict(starts=starts,decisions=decisions,elapsed_ms=round(1000*(time.perf_counter()-start),3))


def exact(engines,ex):
    result={name:[] for name in engines}
    differences={}
    for ms in (500,800):
        x,y=ex.window(ex.onset+ms*16)
        out={k:m.predict(x,agent_audio=y,agent_speaking=True,overlap_ms=ms) for k,m in engines.items()}
        for k,c in out.items():
            result[k].append(dict(ms=ms,p=c.barge_in,echo=c.echo,stop=c.action=="interrupt",compute=c.inference_ms))
        for field in PROTECTED:
            a,b=[getattr(q,field) for q in out.values()]
            if not np.isfinite([a,b]).all():
                raise ValueError("invalid score")
            if a!=b:
                differences[field]=max(abs(a-b),differences.get(field,0))
    return result,differences


def identity(ex):
    h=hashlib.sha256()
    h.update(ex.mic)
    h.update(ex.ref)
    return dict(key=ex.key,call=ex.call,lang=ex.language,source=ex.source,target=ex.target,room=ex.room,
                onset_ms=ex.onset/16 if ex.onset is not None else None,seconds=(len(ex.mic)//2-ex.warm)/16000,
                audio=h.hexdigest())


def evaluate(engines,ex):
    out=identity(ex)
    out["live"]={k:playback(m,DETECTORS[k],ex.mic,ex.ref,ex.warm) for k,m in engines.items()}
    if ex.onset is not None:
        out["fixed"],out["differences"]=exact(engines,ex)
    return out


def journal(name,items,measure,describe,token):
    """An interrupted evaluation can resume at the first unwritten record with the same frozen inputs."""
    path=DEST/(name+".jsonl")
    done=path.with_suffix(".done")
    if done.exists():
        if json.loads(done.read_text())["sha"]!=sha(path) or json.loads(done.read_text())["lock"]!=token:
            raise ValueError("tampered result")
        print(name,"complete",flush=True)
        return
    start=time.monotonic()
    rows=[]
    if path.exists():
        with path.open("rb+") as f:
            while True:
                at=f.tell()
                line=f.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    f.truncate(at)
                    break
                rows.append(json.loads(line))
    count=0
    for i,item in enumerate(items):
        if i<len(rows):
            if rows[i]["lock"]!=token or any(rows[i][k]!=v for k,v in describe(item).items()):
                raise ValueError("changed evaluation prefix")
        else:
            record=measure(item)
            if any(record[k]!=v for k,v in describe(item).items()):
                raise ValueError("inconsistent result")
            with path.open("a") as f:
                f.write(json.dumps(dict(record,lock=token),allow_nan=False,separators=(",",":"))+"\n")
                if i%25==0:
                    f.flush()
                    os.fsync(f.fileno())
            if (i+1)%25==0:
                print(name,i+1,round(time.monotonic()-start,1),"seconds",flush=True)
        count=i+1
    if not count or count<len(rows):
        raise ValueError("missing cases")
    with done.open("x") as f:
        json.dump(dict(n=count,sha=sha(path),lock=token),f)
    print(name,count,"done",round(time.monotonic()-start,1),flush=True)


def load(name,token):
    path=DEST/(name+".jsonl")
    mark=json.loads(path.with_suffix(".done").read_text())
    if mark["lock"]!=token or mark["sha"]!=sha(path):
        raise ValueError("changed trial")
    rows=[json.loads(s) for s in path.read_bytes().splitlines()]
    if len(rows)!=mark["n"] or any(r["lock"]!=token for r in rows):
        raise ValueError("incomplete trial")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sets",nargs="+",choices=SETS,default=SETS)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--dev",action="store_true")
    args=p.parse_args()
    if args.dev:
        from live_cases import conversations
        engines=models(args.threads)
        for condition in ("synthetic","partner","device"):
            case=next(conversations("dev",(condition,)))
            r=evaluate(engines,case)
            print(condition,r["differences"],{k:len(v["decisions"]) for k,v in r["live"].items()})
    else:
        lock=verify()
        engines=models(args.threads)
        for name in args.sets:
            journal("live-"+name,trials(name),lambda ex:evaluate(engines,ex),identity,lock)
        if lock!=verify():
            raise ValueError("changed lock")
