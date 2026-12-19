"""Add the frozen donor to a single Full graph. Existing untimed paths keep their logits."""
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from .intent_copy import WORK, PARENT, N, donor, plan, sha

TRIAL = WORK/"candidate/cuewise-full.onnx"


def attach(m, choice):
    cfg = plan()
    g = m.graph
    if "intent_pcm" in {v.name for v in g.input}:
        raise ValueError("already attached")
    frames = choice["frames"]
    op = {"mean":"ReduceMean","max":"ReduceMax"}[choice["mode"]]
    if frames not in (3,8,15,25) or not 0 < choice["factor"] <= 8 or abs(choice["shift"]) > 4:
        raise ValueError("invalid donor blend")
    body = onnx.compose.add_prefix(donor(),"pc.").graph
    for n in body.node:
        for j,key in enumerate(n.input):
            if key == "pc.chunk":
                n.input[j] = "intent_pcm"
    del body.input[:]
    del body.output[:]

    def const(key,val,dtype=np.float32):
        name = "pc."+key
        body.initializer.append(nh.from_array(np.asarray(val,dtype),name))
        return name

    def add(k,kind,*inputs,**attrs):
        name = "pc."+k
        body.node.append(h.make_node(kind,list(inputs),[name],**attrs))
        return name

    recent = add("recent","Slice","pc.intent",const("starts",[-frames,2],np.int64),
                 const("ends",[50,4],np.int64),const("axes",[1,2],np.int64))
    p = add("floor","ReduceSum",recent,const("classes",[2],np.int64),keepdims=0)
    p = add("pooled",op,p,axes=[1],keepdims=1)
    p = add("p","Clip",p,const("min",1e-5),const("max",1.-1e-5))
    odds = add("odds","Div",p,add("q","Sub",const("one",1.),p))
    shifted = add("shifted","Add",add("logit","Log",odds),const("shift",choice["shift"]))
    change = add("delta","Mul",shifted,const("factor",choice["factor"]))
    # When an older ONNX client supplies no waveform, the original score remains available.
    peak = add("peak","ReduceMax",add("abs","Abs","intent_pcm"),keepdims=0)
    present = add("present","Greater",peak,const("zero",0.))
    updated = add("updated","Add","duplex.barge",change)
    result = add("barge","Where",present,updated,"duplex.barge")
    def shape(name):
        return h.make_tensor_value_info(name,T.FLOAT,["batch",1])
    body.output.append(shape(result))
    plain = h.make_graph([h.make_node("Identity",["duplex.barge"],["plain.barge"])],
                         "no_donor",[],[shape("plain.barge")])
    g.input.append(h.make_tensor_value_info("intent_pcm",T.FLOAT,[1,N]))
    g.initializer.append(nh.from_array(np.zeros((1,N),np.float32),"intent_pcm"))
    index, = [i for i,n in enumerate(g.node) if "history.barge" in n.output]
    node = g.node[index]
    if list(node.input) != ["history.skip","history.zero","duplex.barge"]:
        raise ValueError("changed parent")
    node.input[2] = "intent.adjusted"
    # One waveform per request. For a larger ONNX batch always use the parent.
    g.initializer.append(nh.from_array(np.asarray(1,np.int64),"intent.one"))
    checks = [
        h.make_node("Size",["history.skip"],["intent.batch"]),
        h.make_node("Equal",["intent.batch","intent.one"],["intent.single"]),
        h.make_node("And",["intent.single","overlap_at_500ms"],["intent.timed"]),
        h.make_node("And",["intent.timed","ref.signal"],["intent.active"]),
        h.make_node("If",["intent.active"],["intent.adjusted"],then_branch=body,else_branch=plain)]
    for n in reversed(checks):
        g.node.insert(index,n)
    props = {p.key:p.value for p in m.metadata_props}
    props.update({"cuewise.experimental":"full-v0.9.5","cuewise.intent_pcm":"filtered_onset_v1",
                  "cuewise.intent_source":cfg["donor"]+"@"+cfg["revision"],
                  "cuewise.intent_license":"BSD-2-Clause"})
    h.set_model_props(m,props)
    onnx.checker.check_model(m,full_check=True)


def main():
    sel = json.loads((WORK/"selection.json").read_text())
    if (sel["screen"] != sha(WORK/"screen.json") or sel["code"] != sha("training/model/intent_select.py")
            or sel["variant"]!="both" or sel["clean"]!=sha(WORK/"clean.json")
            or json.loads((WORK/"clean.json").read_text())["filter"]!=sha("python/cuewise/_intent.py")):
        raise ValueError("invalid selection")
    m = onnx.load(PARENT)
    original = list(m.graph.initializer)
    attach(m,sel["choice"])
    if original != list(m.graph.initializer[:len(original)]):
        raise ValueError("changed parent tensors")
    TRIAL.parent.mkdir(exist_ok=True)
    with TRIAL.open("xb") as f:
        f.write(m.SerializeToString())
    info = dict(selection=sha(WORK/"selection.json"),parent=sha(PARENT),model=sha(TRIAL),
                code=sha(__file__),bytes=TRIAL.stat().st_size,outputs=[o.name for o in m.graph.output])
    with (WORK/"trial.json").open("x") as f:
        json.dump(info,f,indent=2)
    print(info)


if __name__ == "__main__":
    main()
