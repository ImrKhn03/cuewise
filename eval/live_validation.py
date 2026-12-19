"""Numerical checks at the actual client boundary, with development data only."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import onnx
import onnxruntime as ort

from cuewise import Cuewise, runtime, _streaming
from model import intent_transport as T, overlap_transport as O, echo_select as E, fixed_program as F
from model import indic_project as I, indic_select as S, regional_build as B
from model.integrity import sha
from live_dev import cases
from live_sources import WORK, DATA
from late_cases import mix
from late_replay import load


def read_weights(g):
    init={k.name:k for k in g.initializer}
    v=lambda name:onnx.numpy_helper.to_array(init["overlap.scores."+name])
    return np.vstack([v("weight"),v("bias")])


def projection(m):
    on=onnx.load(m)
    node=next(n for n in on.graph.node if "barge_in" in n.output)
    yes=next(a.g for a in node.attribute if a.name=="then_branch")
    return read_weights(yes)


def p(z):
    return 1./(1.+np.exp(-np.clip(z,-64.,64.)))


def dynamic(model,name,n,weights):
    data=T.activation(name)
    expected=p(T.projection(data,weights))
    e=O.E.read("live-"+name)
    params,cfg=E.read()
    echo=O.E.predict(e,params,**cfg)
    with np.load(T.FOLDER/(name+".npz")) as vals:
        index=vals["index"]
    offset=0
    case_ids=[]
    count=0
    differences=[]
    for i,ex in enumerate(cases(name)):
        if i>=n:
            break
        s=model.live()
        if ex.warm:
            s.prime(ex.mic[:2*ex.warm],ex.ref[:2*ex.warm])
        end=int(np.searchsorted(data.group,i+1))
        reacted=False
        for x,ref in ex.packets():
            for r in s.push(x,ref,agent_speaking=True):
                if "read_ms" not in r:
                    continue
                if reacted or offset>=end:
                    raise ValueError("extra read")
                row=index[offset]
                expected_t=round(r["at_ms"]*16)-(ex.onset or 0)
                expected_onset=round(r["onset_ms"]*16)-(ex.onset or 0)
                if [i,expected_t,expected_onset,r["read_ms"]]!=list(row[:4]):
                    raise ValueError(f"changed read times {name} {i} {row[:4]} vs {expected_t} {expected_onset}")
                cue=r["cue"]
                if not 0 <= cue["backchannel"]+cue["barge_in"] <= 1.000005:
                    raise ValueError("inconsistent floor probabilities")
                diffs=[abs(cue["barge_in"]-expected[offset]),abs(cue["echo"]-echo[offset])]
                if max(diffs)>1.e-4:
                    raise ValueError(f"read mismatch {name} {i} {offset} {diffs} got {cue['barge_in']} expected {expected[offset]}")
                differences.append(diffs)
                fired=bool(expected[offset]>=.5 and echo[offset]<.5)
                if fired!=(r["action"]=="interrupt"):
                    raise ValueError("action discrepancy")
                offset+=1
                count+=1
                reacted=bool(fired)
        if not reacted and offset!=end:
            raise ValueError("missing read")
        offset=end
        case_ids.append(ex.key)
    return dict(cases=len(case_ids),reads=count,max_error=np.max(differences,0).tolist() if count else [])


def fixed(model,name,n,weights):
    d,g,_=F.load("dev","hive-"+name)
    expected=p(T.projection(d,weights))
    params,cfg=E.read()
    echo=O.E.predict(g,params,**cfg)
    _,rows=load()
    diffs=[]
    for i,row in enumerate(rows[:n]):
        x,y,truth=mix(row,name)
        for j,(ms,stop) in enumerate(((500,len(x)-4800),(800,len(x)))):
            k=2*i+j
            result=model.predict(x[stop-128000:stop],agent_audio=y[stop-128000:stop],
                                 agent_speaking=True,overlap_ms=ms)
            diffs.append([abs(result.barge_in-expected[k]),abs(result.echo-echo[k])])
            if max(diffs[-1])>1.e-4 or (result.action=="interrupt")!=(expected[k]>=.5 and echo[k]<.5):
                raise ValueError(f"fixed read mismatch {name} {i} {ms} {diffs[-1]}")
    return dict(cases=len(rows[:n]),reads=len(diffs),max_error=np.max(diffs,0).tolist())


def indic(model,n):
    params=S.read()
    rows=json.loads((DATA/"indic-dev.json").read_text())["entries"]
    with np.load(I.FOLDER/"indic.npz") as f:
        ok=np.flatnonzero(f["group"]=="dev")
        ids=ok[np.linspace(0,len(ok)-1,min(n,len(ok))).astype(int)]
        x=np.column_stack([f[f"x{i}"][ids] for i in S.FEATURES])
        z=I.components(x,f["side"].T[ids],params)
        expected=p(z@params["mix"]-params["threshold"])
    errs=[]
    for i,j in enumerate(ids):
        a=sf.read(DATA/"indic-dev"/rows[j]["file"],dtype="float32")[0]
        before=model._run(a,None)
        after=model._run(a,None,turn_profile="indic")
        for k,v in before.items():
            if k!="end_of_turn":
                np.testing.assert_array_equal(v,after[k],err_msg=k)
        errs.append(abs(after["end_of_turn"].item()-expected[i]))
    if max(errs)>.0001:
        raise ValueError(f"turn profile discrepancy {max(errs)}")
    for input_ in (np.zeros(2400,"f"),np.zeros(128000,"f")):
        a=model._run(input_,None)
        b=model._run(input_,None,turn_profile="indic")
        np.testing.assert_array_equal(a["end_of_turn"],b["end_of_turn"])
    return dict(cases=len(ids),max_error=float(max(errs)))


def run(path,n,preview):
    opts=ort.SessionOptions()
    opts.log_severity_level=3
    ort.set_default_logger_severity(3)
    model=Cuewise.load(path,threads=2)
    w=projection(path)
    results={}
    if not preview:
        results["indic"]=indic(model,n)
        print("indic",results["indic"],flush=True)
    for name in T.VALID:
        t=time.time()
        results[name]=dynamic(model,name,n,w[:,2:])
        print(name,results[name],round(time.time()-t,1),flush=True)
    if not preview:
        for name in ("synthetic","partner"):
            results["fixed-"+name]=fixed(model,name,n,w[:,:2])
            print("fixed",name,results["fixed-"+name],flush=True)
        with (path.parent/"numeric.json").open("x") as f:
            json.dump(dict(graph=sha(path),code=sha(__file__),n=n,results=results),f,indent=2)


if __name__=="__main__":
    p0=argparse.ArgumentParser()
    p0.add_argument("model",type=Path)
    p0.add_argument("--n",type=int,default=64)
    p0.add_argument("--preview",action="store_true")
    args=p0.parse_args()
    run(args.model,args.n,args.preview)
