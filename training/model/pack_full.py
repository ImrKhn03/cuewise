"""Lossless packing of per-output INT8 projection columns and faster echo correlations."""
from pathlib import Path
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
from .integrity import sha

WORK=Path("runs/full-v094")
BASE=Path("runs/full-v093/fused/cuewise-full.onnx")


def replace_node(g, name, new):
    i,=[i for i,n in enumerate(g.node) if name in n.output]
    del g.node[i]
    for j,node in enumerate(new):
        g.node.insert(i+j,node)


def prune(g):
    used={o.name for o in g.output}
    for i in reversed(range(len(g.node))):
        node=g.node[i]
        if used.intersection(node.output):
            used.update(node.input)
        else:
            del g.node[i]
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name not in used:
            del g.initializer[i]


def qkv(g):
    params={p.name:p for p in g.initializer}
    nodes={o:n for n in g.node for o in n.output}
    for layer in range(4):
        root=f"/encoder/layers.{layer}/self_attn/"
        prefix=f"packed.{layer}."
        finals=[root+k+"_proj/MatMul_output_0" for k in "qkv"]
        qnodes=[nodes[nodes[nodes[n].input[0]].input[0]] for n in finals]
        if any(n.op_type!="MatMulInteger" or n.input[0]!=qnodes[0].input[0] for n in qnodes):
            raise ValueError("incompatible projections")
        for key in ("quantized","scale","zero_point"):
            values=[nh.to_array(params[n.input[1].removesuffix("quantized")+key]) for n in qnodes]
            if any(v.shape!=((384,384) if key=="quantized" else (384,)) for v in values):
                raise ValueError("expected 384 independent output channels")
            g.initializer.append(nh.from_array(np.concatenate(values,axis=-1),prefix+key))
        x=qnodes[0].input[0].removesuffix("_quantized")
        block=[h.make_node("MatMulInteger",[x+"_quantized",prefix+"quantized",x+"_zero_point",prefix+"zero_point"],[prefix+"q"]),
               h.make_node("Cast",[prefix+"q"],[prefix+"float"],to=onnx.TensorProto.FLOAT),
               h.make_node("Mul",[x+"_scale",prefix+"scale"],[prefix+"scales"]),
               h.make_node("Mul",[prefix+"float",prefix+"scales"],[prefix+"value"]),
               h.make_node("Split",[prefix+"value"],finals,axis=-1)]
        for name in finals[1:]:
            replace_node(g,name,[])
        replace_node(g,finals[0],block)


def lags(g):
    # A[t,u] is the dot product between the two normalized spectra.
    # The 41 delays equal the lower diagonals, left padded with zeros.
    t=np.arange(300)
    past=t[None,:]-np.arange(41)[:,None]
    idx=t[None,:]*300+np.maximum(past,0)
    def const(key,value):
        g.initializer.append(nh.from_array(value,"lag."+key))
        return "lag."+key
    def dots(x,y,key):
        return [h.make_node("Transpose",[x],[key+".t"],perm=[0,2,1]),
                h.make_node("MatMul",[key+".t",y],[key+".dots"]),
                h.make_node("Flatten",[key+".dots"],[key+".flat"],axis=1)]
    name="/echo/Concat_40_output_0"
    replace_node(g,name,dots("/echo/Div_1_output_0","/echo/Div_3_output_0","lag")+[
        h.make_node("Gather",["lag.flat",const("index",idx) ],["lag.values"],axis=1),
        h.make_node("Mul",["lag.values",const("scale",(past>=0).astype("f")/80)],[name])])
    name="short.xy.bands"
    idx=np.arange(60)*101+np.arange(41)[:,None]
    replace_node(g,name,dots("short.mic.clean","short.ref.clean","snap")+[
        h.make_node("Gather",["snap.flat",const("snap",idx)],[name],axis=1)])
    # Sum reference power once per frame, then gather the required windows.
    replace_node(g,"short.yy.bands",[
        h.make_node("Mul",["short.ref.clean","short.ref.clean"],["snap.square"]),
        h.make_node("ReduceSum",["snap.square","short.bands"],["snap.power"],keepdims=0),
        h.make_node("Gather",["snap.power","short.lags"],["short.yy.bands"],axis=1)])


def build(pack=True,correlations=True):
    if sha(BASE)!=json.loads((WORK/"plan.json").read_text())["source"]:
        raise ValueError("changed parent")
    m=onnx.load(BASE)
    if pack:
        qkv(m.graph)
    if correlations:
        lags(m.graph)
    prune(m.graph)
    onnx.checker.check_model(m,full_check=True)
    return m
