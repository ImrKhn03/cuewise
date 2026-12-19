"""Release checks for the one-file graph. Run with the same reference on both clients."""
import json
import numpy as np
from cuewise import Cuewise,runtime
from model.playback_branch import edited, BASE, WORK
from model.full_records import ROOT,records,sample,waveform
from model.full_skills import clips
from model.integrity import sha,dataset_key
from model.skill_blend import evaluate, respects, datasets, pair
from voice_check import OUT, trimmed, SCRIPTS, VOICES, duplex, turns
from confirm_blend import samples,record,passes

PATH=WORK/"client/cuewise-full.onnx"


def score(m, a, r, skip):
    return m._run(a,r,raw_echo_when_silent=not skip)


def verify(path):
    a,b=[Cuewise.load(p,threads=4) for p in (BASE,path)]
    if a._outputs!=b._outputs or a.policy!=b.policy or a.languages!=b.languages or not b._optional_echo:
        raise ValueError("interface changed")
    groups=[sample([r for r in records(n) if r.get("event")=="pause"],24)
            for n in ("otospeech_task","open_yap","perit","otospeech_280h")]
    rows=sum(groups,[])
    control=[n for n in b._outputs if n not in ("echo","barge_in","backchannel")]
    counts=0
    for i,row in enumerate(rows):
        x=waveform(row)
        ref=waveform(rows[(i+37)%len(rows)])
        if i%4==0:
            x=x[-16000:]
        for reference in (None,ref):
            prev=score(a,x,reference,False)
            raw=score(b,x,reference,False)
            fast=score(b,x,reference,True)
            for n in control:
                np.testing.assert_array_equal(prev[n],raw[n],err_msg=n)
            for n in b._outputs:
                if n=="echo" and reference is None:
                    continue
                np.testing.assert_array_equal(fast[n],raw[n],err_msg=n)
                if reference is None:
                    np.testing.assert_array_equal(fast[n],prev[n],err_msg=n)
            if a.voice_activity(x)!=b.voice_activity(x):
                raise ValueError("VAD drift")
            counts+=1
    wavs={(v,i):OUT/"elevenlabs"/f"{v}-{i}.wav" for v in range(len(VOICES)) for i in range(len(SCRIPTS))}
    if {p.name:sha(p) for p in wavs.values()}!=json.loads((OUT/"elevenlabs.json").read_text())["wav_sha256"]:
        raise ValueError("changed scripts")
    scripted={k:trimmed(p) for k,p in wavs.items()}
    checks=duplex(b,scripted)
    study=json.loads(open("docs/full-v093.json").read())
    if checks!=study["playback"]["direct_full"]:
        raise ValueError("scripted duplex changed")
    turn=turns(b,scripted,"candidate")
    return dict(pairs=counts,inputs=dataset_key(rows,ROOT),exact_outputs=control,defaults=vars(b.policy),
                outputs=b._outputs,scripted=checks,turns=turn)


def main():
    info=json.loads((WORK/"confirm.json").read_text())
    if info["selection"]!=sha(WORK/"selection.json") or PATH.exists():
        raise ValueError("unexpected scores or output")
    data=datasets()
    prev=evaluate(data,pair(BASE))
    which="parent"
    for name in info["qualified"]:
        params=pair(BASE)
        new=np.load(WORK/"weights.npy",allow_pickle=False)
        for i,k in enumerate(("echo","floor")):
            if name in ("both",k):
                params[:,i]=new[:,i]
        if respects(prev,evaluate(data,params)):
            which=name
            break
    print("selected",which,flush=True)
    m=edited(which)
    staging=WORK/"pending.onnx"
    with staging.open("xb") as f:
        f.write(m.SerializeToString())
    result=verify(staging)
    print("verified",result["pairs"],flush=True)
    net=Cuewise.load(staging,threads=4)
    real={}
    for name,i,row,mic,ref,y in samples():
        cue=net.predict(mic,agent_audio=ref,agent_speaking=True,raw_echo_when_silent=True)
        record(real.setdefault(name,{}),name,row,y,0. if cue.echo is None else cue.echo,cue.barge_in,bool(np.any(ref)))
        if (i+1)%500==0 and name!="300":
            print(name,i+1,flush=True)
    if not passes(info["data"]["parent"],real):
        raise ValueError(f"export regression {real}")
    PATH.parent.mkdir(exist_ok=True)
    staging.rename(PATH)
    result.update(code=sha(__file__),source=sha(BASE),sha256=sha(PATH),bytes=PATH.stat().st_size,
                  choice=which,actual=real,confirmation=sha(WORK/"confirm.json"))
    with (PATH.parent/"package.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(real)


if __name__=="__main__":
    main()
