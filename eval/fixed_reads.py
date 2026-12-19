"""Known-onset calibration uses the same two reads as the host, including negative controls.

The 500 and 800 ms inputs both end at the respective deadline. Capture unedited
floor scores before the v0.9.6 correction, plus frozen donor states. This avoids
mixing a corrected score with an uncorrected training input.
"""
import argparse
import json
import time
import numpy as np
from cuewise import Cuewise, _intent, _echo, _echo_context, runtime
from gru_evidence import encoder
from live_cases import WORK, key
from live_anchors import source
from intent_screen import groups
from late_cases import EARLY, complete, mix, length
from late_replay import load
from model.integrity import sha
from model.live_program import ANCHORS
from model.late_transfer import DEST as BASE, window
from model.full_records import sample
from model.full_skills import clips

DEST=WORK/"fixed"
CONTROL="play"
MODES=("synthetic","partner")
DEV=("floor_dense","open_yap_floor","extra","hive")
NAMES=("barge_in","echo","backchannel","end_of_turn","will_continue","sentence_complete","voice_activity")


def collect(engine,net,x,ref,ms):
    active=bool(np.any(ref))
    raw=engine._run(x,ref,timed_overlap=ms==500)
    base=[raw[k].item() for k in NAMES]
    # Full reads without valid waveform timing preserve the caller-only path.
    valid=bool(active and np.ptp(runtime.features(ref))>=1e-5)
    prefix=runtime.features(x)[0,:,:498]
    correction=bool(valid and np.ptp(prefix,axis=1).max()>=1e-5)
    pcm=window(_intent.residual(x,ref)[-ms*16:])
    p,q,b,a=net.run(None,{"chunk":pcm})
    curves=np.stack([p[0,:,2]+p[0,:,3],p[0,:,3],p[0,:,2],p[0,:,0]+p[0,:,1],p[0,:,4],q[0]])
    h=b[0]
    hidden=np.asarray([h[-1],h[-6:].mean(0),h[-15:].mean(0),h[-25:].mean(0),
                       a[-6:,0].mean(0),a[-20:,0].mean(0)],"f2")
    echo=np.r_[_echo.evidence(x,ref),_echo_context.evidence(x,ref)]
    return np.array(base,"f"),active,valid,correction and np.any(pcm),curves,hidden,echo


def examples(rows,mode):
    if mode=="room":
        for mic,ref,_ in clips("echo",rows):
            yield mic,ref,False
    else:
        for row in rows:
            yield mix(row,mode)


def run(training):
    DEST.mkdir(exist_ok=True)
    engine=Cuewise.load(BASE,threads=2)
    net=encoder()
    if not training:
        dev=groups()
        dev["hive"]=load()[1]
    code=[__file__,_intent.__file__,_echo.__file__,_echo_context.__file__,"eval/late_cases.py",
          "eval/gru_evidence.py","eval/live_anchors.py","eval/intent_screen.py","eval/late_replay.py",
          "training/model/intent_copy.py","training/model/late_transfer.py",str(BASE)]
    for name in ANCHORS if training else ("hive",CONTROL,"floor_dense","open_yap_floor","extra"):
        if training:
            rows=source(name)
            if any(r["split"]!="train" for r in rows):
                raise ValueError("not training records")
        else:
            rows=dev[name] if name==CONTROL else [r for r in dev[name] if complete(r)]
        if not rows:
            raise ValueError("empty set")
        for mode in (("room",) if name==CONTROL else MODES):
            partition="fit" if training else "dev"
            path=DEST/f"{partition}-{name}-{mode}.npz"
            if path.is_file():
                continue
            t=time.perf_counter()
            samples=[]
            for i,(r,(x,y,truth)) in enumerate(zip(rows,examples(rows,mode),strict=True)):
                call=key(r["session"])
                ident=key(r.get("id",call+str(i)))
                for delay,end in ((500,len(x)-4800),(800,len(x))):
                    if end<=0 or len(x)!=len(y):
                        raise ValueError("mismatched inputs")
                    feed=collect(engine,net,x[max(0,end-128000):end],y[max(0,end-128000):end],delay)
                    samples.append((ident,call,delay,truth,*feed))
                if (i+1)%250==0:
                    print(name,mode,i+1,len(rows),round(time.perf_counter()-t,1),flush=True)
            cols=("id","call","ms","y","base","active","valid","correction","intent","h","evidence")
            data=dict(zip(cols,map(np.stack,zip(*samples)),strict=True))
            if any(not np.isfinite(v).all() for k,v in data.items() if k not in ("id","call")):
                raise ValueError("nonfinite captures")
            with path.open("xb") as f:
                np.savez_compressed(f,**data)
            with path.with_suffix(".json").open("x") as f:
                json.dump(dict(code={p:sha(p) for p in code},features=sha(path),name=name,partition=partition,
                               mode=mode,events=len(rows)),f,indent=2)
            print("done",name,mode,len(rows),round(time.perf_counter()-t,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("partition",choices=["fit","dev"])
    run(parser.parse_args().partition=="fit")
