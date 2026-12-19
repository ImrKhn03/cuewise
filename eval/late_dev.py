"""Development evidence only. The fresh validation directory is never read here."""
import json
import numpy as np

from cuewise import Cuewise, runtime
from cuewise._intent import residual
from model.late_transfer import WORK, PARENT, curves, scorer, sha, verify
from model.full_records import ROOT
from model.full_skills import clips
from model.integrity import dataset_key
from intent_screen import groups
from late_cases import mix, complete, EARLY


def run():
    verify()
    model=Cuewise.load(PARENT,threads=3)
    net=scorer()
    info=dict(code=sha(__file__),inputs={},files={},freeze=sha(WORK/"freeze.json"))
    for name,group in groups().items():
        room=name=="play"
        rows=group if room else [r for r in group if complete(r)]
        info["inputs"][name]=dataset_key(rows,ROOT,paired=not room)
        for kind in (("room",) if room else ("partner","synthetic")):
            key=name+"_"+kind
            path=WORK/(key+".npz")
            values=[]
            cases=clips("echo",rows) if room else (mix(r,kind) for r in rows)
            for x,r,y in cases:
                if room:
                    y=False
                # On echo-only controls force the host to ask both questions.
                at=len(x)-4800 if room else EARLY
                if at<=0:
                    raise ValueError("short sample")
                early=model.predict(x[:at],agent_audio=r[:at],agent_speaking=True,overlap_ms=500)
                late=model.predict(x[-128000:],agent_audio=r[-128000:],agent_speaking=True,overlap_ms=800)
                active=(np.ptp(runtime.features(x)[0,:,:498],axis=1).max()>=1e-5 and
                        np.any(r[-128000:]) and np.ptp(runtime.features(r))>=1e-5)
                z=curves(net,residual(x,r))
                values.append(np.r_[bool(y),early.action=="interrupt",late.action=="interrupt",
                                   late.barge_in,active,late.echo>=.5 and np.any(r[-128000:]),z.flatten()])
            a=np.stack(values)
            if not np.isfinite(a).all():
                raise ValueError("bad features")
            with path.open("xb") as f:
                np.savez(f,values=a)
            info["files"][key]=sha(path)
            print(key,len(a),a[:,:3].sum(0),flush=True)
    with (WORK/"dev.json").open("x") as f:
        json.dump(info,f,indent=2)


if __name__=="__main__":
    run()
