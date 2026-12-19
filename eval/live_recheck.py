"""Additional runtime checks for all 431 known-onset development calls."""
import json
import numpy as np
import onnxruntime as ort

from cuewise import Cuewise,_intent
from live_lock import verify,MODEL,DEST
from live_validation import indic,projection,p
from model import fixed_program as F, overlap_transport as O, intent_transport as T
from late_cases import mix
from late_replay import load
from gru_evidence import encoder
from model.late_transfer import window
from model.integrity import sha


def reference_states(net,mic,ref,ms):
    _,_,b,a=net.run(None,{"chunk":window(_intent.residual(mic,ref)[-ms*16:])})
    return np.concatenate([b[0,-n:].mean(0) if key=="last" else a[-n:,0].mean(0)
                           for key,n in T.BLOCKS])


def fixed(engine,net,name,w):
    d,g,_=F.load("dev","hive-"+name)
    approx=p(T.projection(d,w))
    params,config=O.S.read()
    echo=O.E.predict(g,params,**config)
    _,rows=load()
    errors=[]
    actions=[]
    for i,row in enumerate(rows):
        x,y,truth=mix(row,name)
        for j,ms in enumerate((500,800)):
            k=2*i+j
            stop=len(x)-(800-ms)*16
            mic,ref=[u[max(0,stop-128000):stop] for u in (x,y)]
            if truth!=d.y[k] or ms!=d.ms[k]:
                raise ValueError("inconsistent order")
            z=d.x[k].copy()
            h=reference_states(net,mic,ref,ms)
            # The stored training states are half precision. Recompute the
            # reference before judging float32 graph parity at the original tolerance.
            np.testing.assert_array_equal(z[len(T.COLUMNS):],h.astype("f2").astype("f"))
            z[len(T.COLUMNS):]=h
            exact=p(z@w[:-1,j]+w[-1,j])
            cue=engine.predict(mic,agent_audio=ref,agent_speaking=True,overlap_ms=ms)
            decision=cue.action=="interrupt"
            if decision!=bool((exact>=.5 if d.active[k] else d.prior[k]) and echo[k]<.5):
                raise ValueError(f"action mismatch {name} {i} {ms}")
            actions.append(decision)
            if d.active[k]:
                errors.append([abs(cue.barge_in-exact),abs(cue.echo-echo[k]),abs(cue.barge_in-approx[k])])
                if max(errors[-1][:2])>1.e-4:
                    raise ValueError(f"score disagreement {name} {i} {ms} {errors[-1]}")
        if (i+1)%150==0:
            print(name,i+1,flush=True)
    results=F.summary(d,np.asarray(actions))
    errors=np.asarray(errors)
    return dict(cases=len(rows),reads=len(actions),active=len(errors),max_error=errors[:,:2].max(0).tolist(),
                half_precision_max=float(errors[:,2].max()),half_precision_above_tolerance=int(sum(errors[:,2]>1.e-4)),
                action_counts=[*results[2],*results[0],*results[1]])


def run():
    ort.set_default_logger_severity(3)
    lock=verify()
    engine=Cuewise.load(MODEL,threads=2)
    net=encoder()
    w=projection(MODEL)
    old,new=O.evaluation("fixed")
    out=dict(lock=lock,model=sha(MODEL),code=sha(__file__),checks=sha("eval/live_validation.py"),
             fields=["caught","false","early_hit","early_false","late_hit","late_false"])
    for name in ("synthetic","partner"):
        key="hive-"+name
        result=fixed(engine,net,name,w[:,:2])
        if result["cases"]!=431 or result["reads"]!=862:
            raise ValueError("known-onset coverage")
        result.update(parent=O.original(old[key]).tolist(),frozen=O.actual(new[key],w[:,:2]).tolist())
        if result["action_counts"]!=result["frozen"]:
            raise ValueError("rounded development activations changed decisions")
        out[name]=result
        print(name,result,flush=True)
    out["indic"]=indic(engine,524)
    print(out["indic"],flush=True)
    if lock!=verify():
        raise ValueError("changed graph")
    with (DEST/"full-dev.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
