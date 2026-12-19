"""Separate, scripted 500 ms controls with a non-silent history and no real callers."""
import json
import argparse
import numpy as np
from cuewise import Cuewise
from model.intent_copy import PARENT,WORK,sha
from model.intent_build import TRIAL
from model.intent_conservative import CAUTIOUS
from model.echo_data import echo_of,rms
from voice_check import OUT,trimmed,SCRIPTS,VOICES,duplex


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conservative",action="store_true")
    alternate=parser.parse_args().conservative
    candidate=CAUTIOUS if alternate else TRIAL
    files={(v,i):OUT/"elevenlabs"/f"{v}-{i}.wav" for i in range(len(SCRIPTS)) for v in range(len(VOICES))}
    if {p.name:sha(p) for p in files.values()}!=json.loads((OUT/"elevenlabs.json").read_text())["wav_sha256"]:
        raise ValueError("changed recordings")
    audio={k:trimmed(p) for k,p in files.items()}
    models=[Cuewise.load(path,threads=2) for path in (PARENT,candidate)]
    direct=duplex(models[1],audio)
    if direct!=json.loads((PARENT.parent.parent/"timed-check.json").read_text())["scripted"]:
        raise ValueError("ordinary behavior changed")
    out={}
    for voice in (0,1):
        for i in range(8):
            lang=SCRIPTS[i][0]
            # Prepend a prior phrase so the history guard sees a real reference.
            ref=np.concatenate([audio[voice,(i+1)%4+(i//4)*4],np.zeros(4000,"f"),audio[voice,i]])
            ref=ref[:-2400]
            for j,db in enumerate((-20,-10,0)):
                rng=np.random.default_rng((973,voice,i,j))
                echo=echo_of(ref,rng,rms(ref)*10**(db/20))
                echo+=rng.normal(0,.0002,len(ref)).astype("f")
                for label in ("playback_only","barge","ack"):
                    x=echo.copy()
                    if label!="playback_only":
                        idx=next(k for k,s in enumerate(SCRIPTS) if s[:2]==(lang,label))
                        caller=audio[1-voice,idx][:8000]
                        x[-8000:]+=np.pad(caller,(0,8000-len(caller)))
                    row=out.setdefault(lang+"_"+label,dict(n=0,parent=0,candidate=0,echo=0))
                    row["n"]+=1
                    a,b=[m.predict(np.clip(x,-1,1),agent_audio=ref,agent_speaking=True,overlap_ms=500) for m in models]
                    if a.echo!=b.echo:
                        raise ValueError("echo drift")
                    row["parent"]+=int(a.action=="interrupt")
                    row["candidate"]+=int(b.action=="interrupt")
                    row["echo"]+=int(a.echo>=.5)
    filename="conservative-scripts.json" if alternate else "scripts.json"
    with (WORK/filename).open("x") as f:
        json.dump(dict(code=sha(__file__),model=sha(candidate),default=direct,timed=out),f,indent=2)
    print(out)


if __name__=="__main__":
    main()
