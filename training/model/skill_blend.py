"""Search linear combinations of frozen output directions on archived development activations."""
import json
from itertools import product
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from .pack_full import WORK, BASE
from .integrity import sha


def pair(path):
    params={v.name:v for v in onnx.load(path).graph.initializer}
    return np.vstack([nh.to_array(params["duplex."+n]) for n in ("weight","bias")]).astype(float)


def datasets():
    cache=WORK/"screen.npz"
    info=json.loads((WORK/"screen.json").read_text())
    if sha(cache)!=info["sha256"] or info["model"]!=sha(BASE):
        raise ValueError("invalid screening inputs")
    with np.load(cache,allow_pickle=False) as d:
        result={n:d[n].astype(float) for n in d.files}
    source=Path("runs/full-v093")
    prior=json.loads(Path("docs/full-v093.json").read_text())
    for name in ("floor_dense","open_yap_floor","extra","play_val"):
        path=source/(name+".npz")
        if sha(path)!=prior["overlap"]["cache"][name]:
            raise ValueError("changed 500 ms activations")
        with np.load(path,allow_pickle=False) as a:
            n=len(a["y"])
            result[name+"_500"]=np.column_stack((a["features"],a["skip"],np.zeros(n),a["barge"],a["echo"],
                                                   a["y"],np.zeros(n),np.ones(n))).astype(float)
    return result


def counts(name,a,echo,action):
    y,talk=a[:,170].astype(bool),a[:,171].astype(bool)
    if name in ("echo","historical"):
        return {"echo_detected":int(echo[y].sum()),"false_echo":int(echo[~y].sum()),
                "veto":int(echo[talk].sum()),"playback_stops":int(action[y].sum())}
    return {"interruptions":int(action[y].sum()),"false_stops":int(action[~y].sum())}


def evaluate(data,params):
    out={}
    for name,a in data.items():
        z=a[:,161:164]
        e,b=(a[:,:166]@params[:-1]+params[-1]).T
        echo=(a[:,160]+e>=0)|(a[:,167]>.5)
        floor=z[:,1]-np.logaddexp(z[:,0],z[:,2])+b*(a[:,166]==0)
        out[name]=counts(name,a,echo,(floor>=0)&~(echo&(a[:,172]>0)))
    return out


def respects(before,after):
    for n,values in before.items():
        for k,v in values.items():
            if k in ("echo_detected","interruptions"):
                if after[n][k]<v:
                    return False
            elif after[n][k]>v:
                return False
    return True


def main():
    p=pair(BASE)
    previous=Path("runs/full-v092/client/cuewise-full.onnx")
    if sha(previous)!=json.loads(Path("docs/full-v093.json").read_text())["plan"]["parent"]:
        raise ValueError("unverified previous model")
    prior=pair(previous)
    data=datasets()
    before=evaluate(data,p)
    print("original",before,flush=True)
    # Seek a better echo separation by changing the contributions of the two
    # playback similarities, the raw echo logit and the existing bias.
    eye=np.eye(len(p))
    best,echo=0,p[:,0].copy()
    for raw,match,tail,bias in product((-.15,0,.15,.3),(-1,0,1,2,4,6,8),(-2,0,2,4),np.arange(-2.,1.01,.1)):
        candidate=p.copy()
        candidate[:,0]+=raw*eye[160]+match*eye[164]+tail*eye[165]+bias*eye[-1]
        values=evaluate(data,candidate)
        if not respects(before,values):
            continue
        rank=sum(values[k]["echo_detected"]-before[k]["echo_detected"]+
                 4*(before[k]["false_echo"]-values[k]["false_echo"]) for k in ("echo","historical"))
        if rank>best:
            best,echo=rank,candidate[:,0]
    print("echo",best,flush=True)
    # Preserve the history and playback guard. Reweight existing interruption,
    # echo and earlier-model directions without refitting any hidden layer.
    best_b,selected=-1,p.copy()
    selected[:,0]=echo
    for mix,scale,raw,sim,bias in product((-.5,0,.5,1.,1.5),(.85,1.,1.15),(-.1,0,.1),
                                          (-.5,0,.5),np.arange(-.4,.41,.04)):
        candidate=selected.copy()
        candidate[:,1]=scale*p[:,1]+mix*(p[:,1]-prior[:,1])+raw*eye[160]+sim*eye[164]+bias*eye[-1]
        values=evaluate(data,candidate)
        if not respects(before,values):
            continue
        rank=sum(row["interruptions"]-before[k]["interruptions"]+
                 2*(before[k]["false_stops"]-row["false_stops"]) for k,row in values.items() if "interruptions" in row)
        if rank>best_b or (rank==best_b and np.linalg.norm(candidate-p)<np.linalg.norm(selected-p)):
            best_b,selected=rank,candidate
    selected=selected.astype("f")
    if not respects(before,evaluate(data,selected)):
        raise ValueError("rounding caused regression")
    with (WORK/"edit.npy").open("xb") as f:
        np.save(f,selected)
    change=selected-p
    info=dict(code=sha(__file__),source=sha(BASE),previous=sha(previous),edit=sha(WORK/"edit.npy"),
              plan=sha(WORK/"plan.json"),screen=sha(WORK/"screen.npz"),before=before,after=evaluate(data,selected),
              echo_utility=best,floor_utility=best_b,changed=(change!=0).sum(0).tolist(),
              delta_last=change[160:].tolist())
    with (WORK/"edits.json").open("x") as f:
        json.dump(info,f,indent=2)
    print(info["after"],info["changed"],flush=True)


if __name__=="__main__":
    main()
