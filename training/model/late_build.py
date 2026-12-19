"""Assemble a complete Full model. All earlier reads retain the v0.9.4 path."""
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from .late_transfer import WORK, PARENT, DEST, dual, sha, verify
from .intent_copy import plan


def attach(model,weights):
    g=model.graph
    frames=weights["frames"]
    mode={"mean":"ReduceMean","max":"ReduceMax"}[weights["mode"]]
    if (frames not in (5,10,20,40) or not 0<=weights["weight"]<=4 or
        not 0<=weights["activity"]<=1.5 or not -6<=weights["bias"]<=3):
        raise ValueError("unexpected readout")
    b=onnx.compose.add_prefix(dual(),"late.").graph
    for n in b.node:
        for i,key in enumerate(n.input):
            if key=="late.chunk":
                n.input[i]="late_intent_pcm"
    del b.input[:]
    del b.output[:]

    def param(key,val,dtype=np.float32):
        name="late."+key
        b.initializer.append(nh.from_array(np.asarray(val,dtype),name))
        return name

    def op(name,kind,*args,**opts):
        key="late."+name
        b.node.append(h.make_node(kind,list(args),[key],**opts))
        return key

    lo=param("lo",1e-5)
    hi=param("hi",1.-1e-5)
    one=param("one",1.)

    def logit(key,x):
        p=op(key+".p","Clip",x,lo,hi)
        odds=op(key+".odds","Div",p,op(key+".rest","Sub",one,p))
        return op(key+".logit","Log",odds)

    def cut(key,x,start,end,axis):
        return op(key,"Slice",x,param(key+".start",start,np.int64),
                  param(key+".end",end,np.int64),param(key+".axis",axis,np.int64))

    recent=cut("recent","late.intent",[-frames,2],[50,4],[1,2])
    floor=op("either","ReduceSum",recent,param("class",[2],np.int64),keepdims=0)
    p=op("floor",mode,floor,axes=[1],keepdims=1)
    q=op("activity","ReduceMean",cut("tail","late.vad",[-8],[50],[1]),axes=[1],keepdims=1)
    features=op("features","Concat",logit("intent",p),logit("voice",q),axis=1)
    col=param("weight",[[weights["weight"]],[weights["activity"]]])
    score=op("projection","MatMul",features,col)
    delta=op("correction","Add",score,param("bias",weights["bias"]))
    changed=op("barge","Add","duplex.barge",delta)
    peak=op("peak","ReduceMax",op("abs","Abs","late_intent_pcm"),keepdims=0)
    result=op("out","Where",op("present","Greater",peak,param("zero",0.)),changed,"duplex.barge")

    def tensor(key):
        return h.make_tensor_value_info(key,T.FLOAT,["batch",1])

    b.output.append(tensor(result))
    plain=h.make_graph([h.make_node("Identity",["duplex.barge"],["late.original"])],
                       "original",[],[tensor("late.original")])
    for key,value,kind in (("late_intent_pcm",np.zeros((1,16000),"f"),T.FLOAT),
                           ("overlap_at_800ms",np.asarray(False),T.BOOL)):
        g.input.append(h.make_tensor_value_info(key,kind,list(value.shape)))
        g.initializer.append(nh.from_array(value,key))
    g.initializer.append(nh.from_array(np.asarray(1,np.int64),"late.single_size"))
    pos,=[i for i,n in enumerate(g.node) if "history.barge" in n.output]
    node=g.node[pos]
    if list(node.input)!=["history.skip","history.zero","duplex.barge"]:
        raise ValueError("changed base")
    node.input[2]="late.adjusted"
    checks=[
        h.make_node("Size",["history.skip"],["late.batch"]),
        h.make_node("Equal",["late.batch","late.single_size"],["late.single"]),
        h.make_node("Not",["overlap_at_500ms"],["late.not_early"]),
        h.make_node("And",["late.not_early","overlap_at_800ms"],["late.timed"]),
        h.make_node("And",["late.single","late.timed"],["late.request"]),
        h.make_node("And",["late.request","ref.signal"],["late.active"]),
        h.make_node("If",["late.active"],["late.adjusted"],then_branch=b,else_branch=plain)]
    for n in reversed(checks):
        g.node.insert(pos,n)
    p=plan()
    props={v.key:v.value for v in model.metadata_props}
    props.update({"cuewise.experimental":"full-v0.9.6","cuewise.late_intent":"filtered_800_v1",
                  "cuewise.intent_source":p["donor"]+"@"+p["revision"],"cuewise.intent_license":"BSD-2-Clause"})
    h.set_model_props(model,props)
    onnx.checker.check_model(model,full_check=True)


def main():
    verify()
    choice=json.loads((WORK/"choice.json").read_text())
    if choice["dev"]!=sha(WORK/"dev.json") or choice["code"]!=sha("training/model/late_select.py"):
        raise ValueError("selection changed")
    m=onnx.load(PARENT)
    original=[t.SerializeToString() for t in m.graph.initializer]
    attach(m,choice["choice"])
    if original!=[v.SerializeToString() for v in m.graph.initializer[:len(original)]]:
        raise ValueError("changed source weights")
    DEST.parent.mkdir(exist_ok=True)
    with DEST.open("xb") as f:
        f.write(m.SerializeToString())
    result=dict(code=sha(__file__),model=sha(DEST),parent=sha(PARENT),choice=sha(WORK/"choice.json"),
                bytes=DEST.stat().st_size,outputs=[o.name for o in m.graph.output])
    with (WORK/"trial.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(result)


if __name__=="__main__":
    main()
