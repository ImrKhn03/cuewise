"""Freeze the joint candidate before the 43-call interruption replay."""
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
import torch

from cuewise import Cuewise, vad, runtime
from .activity import WORK, PLAN, FINAL
from .activity_build import Branch, base_model, load_activity
from .full_skills import clips
from .overlap_cache import groups
from .integrity import sha

TRIAL=WORK/"trial.onnx"
CLIENT=WORK/"client/cuewise-full.onnx"


def attach(m, w, b):
    if w.shape!=(173,) or np.ndim(b)!=0:
        raise ValueError("invalid floor parameters")
    g=m.graph
    softmax,=[n for n in g.node if list(n.output)==["/Softmax_1_output_0"]]
    if list(softmax.input)!=["duplex.floor_logits"]:
        raise ValueError("unexpected input")
    gather=[n for n in g.node if list(n.output) in (["backchannel"],["barge_in"])]
    if len(gather)!=2:
        raise ValueError("unexpected floor outputs")
    for n in [softmax,*gather]:
        g.node.remove(n)
    br=Branch(g)
    c,op=br.const,br.op
    blocks=op("blocks","Reshape","speech.curve",c("shape",[-1,7,10],np.int64))
    avg=op("avg","ReduceMean",blocks,axes=[2],keepdims=0)
    x=op("features","Concat","duplex.features",avg,axis=1)
    raw=op("residual","Add",op("linear","MatMul",x,c("weight",w[:,None])),c("bias",b))
    delta=op("correction","Where","history.skip","history.zero",raw)
    change=op("delta","Mul",delta,"duplex.axis_mask")
    softmax.input[0]=op("floor","Add","duplex.floor_logits",change)
    g.node.extend([softmax,*gather])
    onnx.checker.check_model(m,full_check=True)


def main():
    torch.set_num_threads(1)
    info=json.loads((WORK/"overlap.json").read_text())
    if (sha(WORK/"overlap.npz")!=info["weights"] or sha(WORK/"activity.npz")!=info["activity"]
            or sha(PLAN)!=info["plan"] or TRIAL.exists()):
        raise ValueError("check fit or trial")
    m=base_model()
    with np.load(WORK/"overlap.npz",allow_pickle=False) as f:
        w,b=f["weight"],f["bias"]
    attach(m,w,b)
    init={x.name:x for x in m.graph.initializer}
    original=onnx.load(FINAL)
    if any(init[v.name]!=v for v in original.graph.initializer) or list(m.graph.output[:-1])!=list(original.graph.output):
        raise ValueError("original graph changed")
    with TRIAL.open("xb") as f:
        f.write(m.SerializeToString())
    a,c=[Cuewise.load(p,threads=2) for p in (FINAL,TRIAL)]
    if a.policy!=c.policy or c.policy.barge_threshold!=.5:
        raise ValueError("threshold changed")
    layers=vad.weights(TRIAL)
    errors=[]
    for mic,ref,_ in clips("floor_dense_mixed",groups()["extra"][:16]):
        x=runtime.features(mic)
        feeds={"input_features":x,"agent_features":runtime.features(ref)}
        old,new=[model._session.run(None,feeds) for model in (a,c)]
        for name,l,r in zip(a._outputs,old,new):
            if name not in ("backchannel","barge_in"):
                np.testing.assert_array_equal(l,r)
        errors.append(abs(vad.probability(layers,x[0,:,699:799])-new[-1].item()))
    if max(errors)>1e-5:
        raise ValueError("VAD numerics changed")
    result=dict(candidate=sha(TRIAL),source=sha(FINAL),code=sha(__file__),weights=sha(WORK/"overlap.npz"),
                vad=sha(WORK/"activity.npz"),samples=len(errors),max_error=max(errors),
                outputs=[o.name for o in m.graph.output],defaults=vars(c.policy),
                new_parameters=sum(nh.to_array(t).size for t in m.graph.initializer if
                                   t.name.startswith(("speech.W","speech.b")) and t.name!="speech.bias")+174)
    with (WORK/"trial.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(result)


if __name__=="__main__":
    main()
