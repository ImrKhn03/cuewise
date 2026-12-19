"""Build development-only projections for a direct weight-space search."""
import json
import numpy as np
import onnx
import onnxruntime as ort
from cuewise import runtime
from model.pack_full import BASE, WORK
from model.integrity import sha, dataset_key
from model.full_records import ROOT, records, sample, FLOOR, guard
from model.full_skills import clips
from model.activity import EXTRA
from model.overlap_cache import eligible
from prepare_duplex import Silero
from prepare_derived import echo_rows


def dev_groups():
    data=[json.loads(r) for r in EXTRA.read_text().splitlines()]
    floor, echoes=[],[]
    vad=Silero()
    for session in sorted({r["session"] for r in data}):
        group=[r for r in data if r["session"]==session]
        selected=[{**r,"reaction_s":.5} for r in sample(eligible(group),48)]
        floor.extend(selected)
        echoes.extend(echo_rows(group,selected,ROOT,vad,dict(agent_alone=30,double_talk=48,caller_alone=8)))
    historical=sample(records("echo"),2048)[1408:]
    reference=json.loads(open("docs/full-v092.json").read())["client"]["fresh-skills"]
    for name,rows in (("historical",historical),("echo",echoes)):
        if dataset_key(rows,ROOT)!=reference[name+"_inputs"]:
            raise ValueError("changed echo development set")
    return {"echo":echoes,"historical":historical,"extra":floor,**{n:sample(eligible(records(n)),10000) for n in FLOOR}}


def instrument(m):
    for name,dim in (("duplex.features",166),("history.skip",1),("short.direct",0)):
        shape=["batch",dim] if dim else ["batch"]
        kind=onnx.TensorProto.BOOL if name=="history.skip" else onnx.TensorProto.FLOAT
        m.graph.output.append(onnx.helper.make_tensor_value_info(name,kind,shape))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    return ort.InferenceSession(m.SerializeToString(),opts,providers=["CPUExecutionProvider"])


def main():
    if sha(BASE)!=json.loads((WORK/"plan.json").read_text())["source"]:
        raise ValueError("different weights")
    net=instrument(onnx.load(BASE))
    groups=dev_groups()
    guard(r for group in groups.values() for r in group)
    packed={}
    for name,rows in groups.items():
        echo=name in ("echo","historical")
        values=[]
        for r,(mic,ref,y) in zip(rows,clips("echo" if echo else "floor_dense_mixed",rows)):
            if not echo:
                mic,ref=mic[:-3200],ref[:-3200]
            x,skip,direct,barge,p=net.run(["duplex.features","history.skip","short.direct","barge_in","echo"],
                 {"input_features":runtime.features(mic),"agent_features":runtime.features(ref)})
            values.append(np.r_[x[0],skip.item(),direct.item(),barge.item(),p.item(),y,
                                  r.get("kind")=="double_talk",bool(np.any(ref))])
        packed[name]=np.stack(values)
        print(name,len(rows),flush=True)
    with (WORK/"screen.npz").open("xb") as f:
        np.savez(f,**packed)
    report=dict(sha256=sha(WORK/"screen.npz"),code=sha(__file__),model=sha(BASE),
                inputs={n:dataset_key(v,ROOT,paired=True) for n,v in groups.items()})
    with (WORK/"screen.json").open("x") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    main()
