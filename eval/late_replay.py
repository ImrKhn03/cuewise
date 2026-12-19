"""Single-pass, matched-time validation on the separate speaker-screened calls."""
import json
from pathlib import Path
import numpy as np
from cuewise import Cuewise, runtime, vad
from model.late_transfer import WORK, PARENT, DEST, sha, verify
from model.intent_build import TRIAL
from model.integrity import dataset_key
from model.full_records import ROOT, guard
from model.full_skills import clips
from prepare_derived import echo_rows
from prepare_duplex import Silero
from late_cases import selected, mix, pcm, EARLY
from fresh_duplex import MANIFEST


def load():
    verify()
    fresh=json.loads((WORK/"fresh.json").read_text())
    build=json.loads((WORK/"trial.json").read_text())
    if (fresh["manifest"]!=sha(MANIFEST) or build["model"]!=sha(DEST)
            or build["choice"]!=sha(WORK/"choice.json") or build["code"]!=sha("training/model/late_build.py")
            or fresh["code"]!=sha("eval/fresh_duplex.py")):
        raise ValueError("changed trial or calls")
    base=[json.loads(l) for l in MANIFEST.read_text().splitlines()]
    if any(r["split"]!="val" or r["corpus"]!="datahive" for r in base):
        raise ValueError("wrong split")
    guard(base)
    sessions={r["session"] for r in base}
    ids={r["speaker_global"] for r in base}
    if len(ids)!=fresh["speakers"] or len(sessions)!=fresh["sessions"]:
        raise ValueError("speaker mismatch")
    return base,selected(base)


def events(model,x,ref,strong):
    detector=model.vad(room_guard=strong)
    # Window starts 1280 ms before the known onset. Use streaming packets only.
    a,b=pcm(x[-33280:]),pcm(ref[-33280:])
    if len(a)!=66560 or len(b)!=len(a):
        raise ValueError("short VAD window")
    starts=[]
    prior=False
    for i in range(0,len(a),1024):
        event=detector.push(a[i:i+1024],b[i:i+1024])
        ms=int(event["at_ms"])-1280
        if ms==0:
            prior=event["speaking"]
        if event["event"]=="speech_start":
            starts.append(ms)
    return [int(prior),next((v for v in starts if 0<v<=500),-1),int(any(v>0 for v in starts))]


def measure(engines,x,ref,y,early,probe,stream,session):
    old,transfer,new=engines
    def read(model,pos,ms):
        return model._run(x[max(0,pos-128000):pos],ref[max(0,pos-128000):pos],
                          timed_overlap=ms==500,late_overlap=ms==800)
    first=read(old,early,500)
    other=read(transfer,early,500)
    late=read(old,len(x),800)
    candidate=read(new,len(x),800)
    if probe:
        copy=read(new,early,500)
        for k in first:
            np.testing.assert_array_equal(first[k],copy[k],err_msg=k)
    for key in candidate:
        if key not in ("barge_in","backchannel"):
            np.testing.assert_array_equal(late[key],candidate[key],err_msg=key)
            np.testing.assert_array_equal(first[key],other[key],err_msg=key)
    def decision(scores,pos):
        live=np.any(ref[max(0,pos-128000):pos])
        return bool(scores["barge_in"].item()>=.5 and not (live and scores["echo"].item()>=.5))
    row=dict(session=session,y=bool(y),first=decision(first,early),transfer=decision(other,early),
             late=decision(late,len(x)),new=decision(candidate,len(x)),echo=bool(late["echo"].item()>=.5))
    if stream:
        row["vad"]=[events(new,x,ref,s) for s in (False,True)]
    return row


def main():
    base,rows=load()
    sessions=sorted({r["session"] for r in base})
    teacher=Silero()
    room=[]
    for s in sessions:
        group=[r for r in base if r["session"]==s]
        group=[r for r in group if r["decision_time"]>8.5]
        room+=echo_rows(group,[],ROOT,teacher,dict(agent_alone=12,double_talk=0,caller_alone=0))
    engines=[Cuewise.load(p,threads=4) for p in (PARENT,TRIAL,DEST)]
    if (any(m.policy!=engines[0].policy or m._outputs!=engines[0]._outputs for m in engines)
            or engines[0].policy.barge_threshold!=.5 or engines[0].policy.echo_threshold!=.5):
        raise ValueError("unexpected defaults")
    files=[__file__,runtime.__file__,vad.__file__,"python/cuewise/_intent.py","eval/late_cases.py",
           "training/prepare_derived.py","training/prepare_duplex.py","training/labels.py"]
    record=dict(code={str(Path(f).resolve().relative_to(Path.cwd())):sha(f) for f in files},
                trial=sha(WORK/"trial.json"),fresh=sha(WORK/"fresh.json"),calls=len(sessions),
                manifest=dataset_key(rows,ROOT,paired=True),room=dataset_key(room,ROOT),
                graphs=[sha(p) for p in (PARENT,TRIAL,DEST)],outputs=engines[2]._outputs)
    with (WORK/"replay-lock.json").open("x") as f:
        json.dump(record,f,indent=2)
    print("events",len(rows),"room windows",len(room),flush=True)
    for kind in ("synthetic","partner","room"):
        rset=room if kind=="room" else rows
        samples=clips("echo",room) if kind=="room" else (mix(r,kind) for r in rows)
        seen={}
        with (WORK/(kind+".jsonl")).open("x") as f:
            for i,(r,(x,ref,label)) in enumerate(zip(rset,samples,strict=True)):
                control=kind=="room"
                if control and not label:
                    continue
                if control and len(x)<33280:
                    raise ValueError("short control")
                idx=sessions.index(r["session"])
                seen[idx]=seen.get(idx,0)+1
                result=measure(engines,x,ref,label and not control,len(x)-4800 if control else EARLY,
                               i<96,control or seen[idx]<=10,idx)
                f.write(json.dumps(result)+"\n")
                if (i+1)%200==0:
                    print(kind,i+1,flush=True)
        record[kind]=dict(count=sum(seen.values()),sha=sha(WORK/(kind+".jsonl")))
        print(kind,record[kind]["count"],flush=True)
    with (WORK/"replay.json").open("x") as f:
        json.dump(record,f,indent=2)


if __name__=="__main__":
    main()
