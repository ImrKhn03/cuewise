"""Repeat the scripted English/Hindi checks at both observation times."""
import json
import numpy as np

from cuewise import Cuewise
from model.late_transfer import WORK, PARENT, DEST, sha, verify
from model.echo_data import echo_of, rms
from voice_check import OUT, trimmed, SCRIPTS, VOICES, duplex


def main():
    verify()
    files={(v,i):OUT/"elevenlabs"/f"{v}-{i}.wav" for i in range(len(SCRIPTS)) for v in range(len(VOICES))}
    if {p.name:sha(p) for p in files.values()}!=json.loads((OUT/"elevenlabs.json").read_text())["wav_sha256"]:
        raise ValueError("changed scripting audio")
    audio={k:trimmed(p) for k,p in files.items()}
    models=[Cuewise.load(path,threads=3) for path in (PARENT,DEST)]
    direct=duplex(models[1],audio)
    if direct!=json.loads((PARENT.parent.parent/"timed-check.json").read_text())["scripted"]:
        raise ValueError("untimed scripted drift")
    out={}
    for voice in (0,1):
        for i in range(8):
            lang=SCRIPTS[i][0]
            ref=np.concatenate([audio[voice,(i+1)%4+(i//4)*4],np.zeros(4000,"f"),audio[voice,i]])[:-2400]
            for j,db in enumerate((-20,-10,0)):
                rng=np.random.default_rng((973,voice,i,j))
                echo=echo_of(ref,rng,rms(ref)*10**(db/20))
                echo+=rng.normal(0,.0002,len(ref)).astype("f")
                for label in ("playback_only","barge","ack"):
                    x=echo.copy()
                    if label!="playback_only":
                        idx=next(k for k,s in enumerate(SCRIPTS) if s[:2]==(lang,label))
                        caller=audio[1-voice,idx][:12800]
                        x[-12800:]+=np.pad(caller,(0,12800-len(caller)))
                    row=out.setdefault(lang+"_"+label,dict(n=0,early=0,parent=0,candidate=0))
                    row["n"]+=1
                    def run(m,ms):
                        end=len(x)-(800-ms)*16
                        return m.predict(np.clip(x[:end],-1,1),agent_audio=ref[:end],
                                         agent_speaking=True,overlap_ms=ms).action=="interrupt"
                    e=run(models[0],500)
                    if e!=run(models[1],500):
                        raise ValueError("early behavior changed")
                    row["early"]+=int(e)
                    for model,key in zip(models,("parent","candidate")):
                        row[key]+=int(e or run(model,800))
    with (WORK/"scripts.json").open("x") as f:
        json.dump(dict(code=sha(__file__),parent=sha(PARENT),model=sha(DEST),default=direct,timed=out),f,indent=2)
    print(out)


if __name__=="__main__":
    main()
