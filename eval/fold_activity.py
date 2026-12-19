"""Fold the verified logit edit into v0.9.2's existing weights and replay the resulting file."""
import json
import numpy as np
import onnx
from onnx import numpy_helper as nh
from cuewise import Cuewise, runtime, vad
from model.activity_full import WORK, CLIENT
from model.integrity import sha,dataset_key
from model.full_records import ROOT, records, sample, guard
from model.overlap_cache import eligible
from model.full_skills import clips
from model.duplex_fit import floor_report

DEST=WORK/"fused/cuewise-full.onnx"


def merge(w,b,extra,shift):
    if w.shape!=(166,2) or b.shape!=(2,) or extra.shape!=(173,1) or shift.shape!=():
        raise ValueError("unexpected parameter dimensions")
    if np.any(extra[166:]) or not all(np.isfinite(a).all() for a in (w,b,extra,shift)):
        raise ValueError("incompatible correction")
    weight,bias=w.copy(),b.copy()
    weight[:,1]+=extra[:166,0]
    bias[1]+=shift
    return weight,bias


def main():
    info=json.loads((CLIENT.parent/"package.json").read_text())
    confirm=json.loads((WORK/"confirm.json").read_text())
    if (not info["floor_edit"] or sha(CLIENT)!=info["sha256"] or sha(CLIENT)!=confirm["trial"]
            or sha(WORK/"confirm.json")!=info["decision"] or DEST.exists()):
        raise ValueError("verify inputs")
    trial=onnx.load(CLIENT)
    model=onnx.load(WORK/"probe.onnx")
    params={t.name:t for t in model.graph.initializer}
    values={t.name:t for t in trial.graph.initializer}
    if any(values[n]!=p for n,p in params.items()):
        raise ValueError("incompatible graph")
    names=("duplex.weight","duplex.bias")
    w,b,delta,shift=[nh.to_array(values[n]) for n in (*names,"speech.weight","speech.bias")]
    new=merge(w,b,delta,shift)
    for name,arr in zip(names,new):
        params[name].CopyFrom(nh.from_array(arr,name))
    onnx.checker.check_model(model,full_check=True)
    DEST.parent.mkdir(exist_ok=True)
    with DEST.open("xb") as f:
        f.write(model.SerializeToString())
    cw=Cuewise.load(DEST,threads=4)
    old=Cuewise.load(CLIENT,threads=2)
    if cw.policy!=old.policy or cw._outputs!=old._outputs:
        raise ValueError("policy or output change")
    rows=sample(eligible(records("otospeech_280h")),1505)
    guard(rows)
    if dataset_key(rows,ROOT,paired=True)!=confirm["inputs"]:
        raise ValueError("changed data")
    replay={300:[],500:[]}
    errors=[]
    for i,(mic,ref,y) in enumerate(clips("floor_dense_mixed",rows)):
        for ms in (500,300):
            end=len(mic)-(500-ms)*16
            x,r=mic[:end],ref[:end]
            cue=cw.predict(x,agent_audio=r,agent_speaking=True)
            replay[ms].append((y,cue.action=="interrupt"))
            if i%50==0:
                prior=old.predict(x,agent_audio=r,agent_speaking=True)
                for k in ("language","language_probability","phone_line","noise","speaking_rate","sentence_complete",
                          "echo","end_of_turn","will_continue","voice_activity","action"):
                    if getattr(prior,k)!=getattr(cue,k):
                        raise ValueError(f"changed {k}")
                errors.extend([abs(prior.barge_in-cue.barge_in),abs(prior.backchannel-cue.backchannel)])
        if (i+1)%250==0:
            print(i+1,flush=True)
    results={str(k):floor_report(*np.array(rows,dtype=bool).T) for k,rows in replay.items()}
    if max(errors)>1e-5 or any(v!=confirm["results"][k]["trial"] for k,v in results.items()):
        raise ValueError("fused graph did not reproduce the trial")
    report=dict(code=sha(__file__),sha256=sha(DEST),source=sha(CLIENT),probe=sha(WORK/"probe.onnx"),
                bytes=DEST.stat().st_size,outputs=cw._outputs,changed_weights=int(np.sum(w!=new[0])),
                changed_biases=int(np.sum(b!=new[1])),removed_ops=len(trial.graph.node)-len(model.graph.node),
                max_error=max(errors),compared=len(errors)//2,inputs=confirm["inputs"],results=results)
    with (DEST.parent/"package.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=="__main__":
    main()
