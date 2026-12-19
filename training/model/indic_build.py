"""Embed the optional mapped Indic classifier without changing the global turn path."""
import numpy as np
from onnx import helper as h
from .live_ops import Ops,identity,option,rename
from .indic_project import ORIGIN,DONOR_SHA


def attach(m,params):
    g=m.graph
    if "regional.features" not in {k for n in g.node for k in n.output}:
        raise ValueError("the regional features are required")
    rename(g,"end_of_turn","turn.parent")
    option(g,"indic_request",False)
    block=Ops("turn.indic")
    def linear(key,index,x):
        return block.affine(key,x,params[index+".weight"].T,params[index+".bias"])
    x="regional.features"
    a=linear("aligned","0",x)
    z=block.op("normalized","LayerNormalization",a,block.param("norm.weight",params["1.weight"]),
               block.param("norm.bias",params["1.bias"]),epsilon=1.e-5,axis=-1)
    root=block.param("sqrt2",np.sqrt(2.))
    one=block.param("one",1.)
    half=block.param("half",.5)
    def gelu(name,value):
        error=block.op(name+".erf","Erf",block.op(name+".argument","Div",value,root))
        s=block.op(name+".cdf","Add",error,one)
        return block.op(name,"Mul",block.op(name+".prod","Mul",value,s),half)
    hidden=linear("hidden","4",gelu("activation",z))
    donor=linear("output","6",gelu("second",hidden))
    aux=block.affine("aux",x,params["aux.weight"],params["aux.bias"])
    aux=block.op("aux.shifted","Sub",aux,block.param("aux.center",[0.,.5]))
    aux=block.op("aux.scaled","Mul",aux,block.param("aux.scale",[1.,4.]))
    end=block.column("parent",block.logit("end","turn.parent"))
    sentence=block.column("sentence",block.logit("completion","sentence_complete"))
    basis=block.op("scores","Concat",donor,aux,end,sentence,axis=1)
    blended=block.op("projection","MatMul",basis,block.param("weights",params["mix"]))
    logit=block.op("logit","Sub",blended,block.param("threshold",params["threshold"]))
    # A window of digital silence contains no endpoint evidence. Keep the
    # parent's calibrated response for a flat microphone in each batch row.
    high=block.op("high","ReduceMax","input_features",axes=[1,2],keepdims=0)
    low=block.op("low","ReduceMin","input_features",axes=[1,2],keepdims=0)
    span=block.op("range","Sub",high,low)
    voiced=block.op("nonflat","Greater",span,block.param("minimum",1.e-5))
    probability=block.op("probability","Sigmoid",logit)
    block.result(block.op("out","Where",voiced,probability,"turn.parent"))
    g.node.append(h.make_node("If",["indic_request"],["end_of_turn"],name="turn.profile",
                              then_branch=block.g,else_branch=identity("turn.legacy",["turn.parent"])))
    meta={v.key:v.value for v in m.metadata_props}
    meta.update({"cuewise.turn_profile":"indic_v1","cuewise.indic_source":ORIGIN,
                 "cuewise.indic_sha256":DONOR_SHA,"cuewise.indic_license":"BSD-2-Clause"})
    h.set_model_props(m,meta)
