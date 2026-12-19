"""Keep one graph. Allow a host that discards absent-reference echo to declare it unavailable."""
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from .pack_full import build, WORK, BASE
from .integrity import sha


def ancestors(g,roots,stop=()):
    used=set(roots)
    for n in reversed(g.node):
        if used.intersection(n.output) and not set(stop).intersection(n.output):
            used.update(n.input)
    return used


def branch(model):
    g=model.graph
    # Preserve the complete reference computation by default. This optional input
    # avoids returning an arbitrary raw echo score when the caller requests none.
    targets=("duplex.barge","echo")
    keep=ancestors(g,[v.name for v in g.output],targets)
    keep.difference_update(targets)
    needed=ancestors(g,targets)
    inside=needed-keep
    nodes=[n for n in g.node if set(n.output).intersection(inside)]
    rest=[n for n in g.node if not set(n.output).intersection(inside)]
    local=[v for v in g.initializer if v.name in inside]
    outer=[v for v in g.initializer if v.name not in inside]
    outputs=[h.make_tensor_value_info(name+".active",onnx.TensorProto.FLOAT,shape)
             for name,shape in zip(targets,(["batch",1],["batch"]))]
    for n in nodes:
        for i,key in enumerate(n.output):
            if key in targets:
                n.output[i]=key+".active"
    active=h.make_graph(nodes,"playback",[],outputs,initializer=local)
    silent=h.make_graph([
        h.make_node("Cast",["history.absent"],["blank.column"],to=onnx.TensorProto.FLOAT),
        h.make_node("Mul",["blank.column","history.zero"],["blank.delta"]),
        h.make_node("Squeeze",["blank.delta","history.column"],["blank.echo"])],
        "missing",[],[h.make_tensor_value_info("blank.delta",onnx.TensorProto.FLOAT,["batch",1]),
                      h.make_tensor_value_info("blank.echo",onnx.TensorProto.FLOAT,["batch"])])
    # An overridable initializer keeps the original two-input API for raw callers.
    switch="raw_echo_when_silent"
    outer.append(nh.from_array(np.asarray(True),switch))
    g.input.append(h.make_tensor_value_info(switch,onnx.TensorProto.BOOL,[]))
    # Never bypass the branch when any batch element has a varying playback signal.
    pos=next(i for i,n in enumerate(rest) if "history.barge" in n.output)
    condition=[
        h.make_node("Cast",["history.silent"],["ref.quiet"],to=onnx.TensorProto.INT64),
        h.make_node("ReduceMin",["ref.quiet"],["ref.all_quiet"],keepdims=0),
        h.make_node("Cast",["ref.all_quiet"],["ref.none"],to=onnx.TensorProto.BOOL),
        h.make_node("Not",["ref.none"],["ref.signal"]),
        h.make_node("Or",["ref.signal",switch],["ref.required"]),
        h.make_node("If",["ref.required"],list(targets),then_branch=active,else_branch=silent)]
    del g.node[:]
    g.node.extend(rest[:pos]+condition+rest[pos:])
    del g.initializer[:]
    g.initializer.extend(outer)
    props={v.key:v.value for v in model.metadata_props}
    props.update({"cuewise.experimental":"full-v0.9.4","cuewise.optional_raw_echo":"true"})
    h.set_model_props(model,props)
    onnx.checker.check_model(model,full_check=True)
    return model


def edited(which):
    import json
    info=json.loads((WORK/"selection.json").read_text())
    if which not in ("parent","both","echo","floor") or sha(WORK/"weights.npy")!=info["weights"]:
        raise ValueError("unknown edit")
    m=build()
    w=np.load(WORK/"weights.npy",allow_pickle=False)
    for item in m.graph.initializer:
        if item.name not in ("duplex.weight","duplex.bias"):
            continue
        value=nh.to_array(item).copy()
        candidate=w[:-1] if value.ndim==2 else w[-1]
        for i,name in enumerate(("echo","floor")):
            if which in (name,"both"):
                value[...,i]=candidate[...,i]
        item.CopyFrom(nh.from_array(value,item.name))
    return branch(m)
