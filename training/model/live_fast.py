"""Lossless CPU packing for the eight-second Full graph. Check all outputs after every rewrite."""
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from .pack_full import replace_node


def param(g,key,value):
    g.initializer.append(nh.from_array(np.asarray(value),key))
    return key


def attention(g,*,strided=False):
    """Fold exact powers of two and packed biases into existing QKV projections."""
    init={v.name:v for v in g.initializer}
    constants={}
    remove=set()
    for i in range(4):
        p=f"packed.{i}."
        r=f"/encoder/layers.{i}/self_attn/"
        v=f"model.encoder.layers.{i}.self_attn."
        scales=nh.to_array(init[p+"scale"]).copy()
        qb=nh.to_array(init[v+"q_proj.bias"])
        vb=nh.to_array(init[v+"v_proj.bias"])
        if scales.shape!=(1152,) or qb.shape!=(384,) or vb.shape!=(384,):
            raise ValueError("unexpected attention dimensions")
        mul,=[n for n in g.node if r+"Mul_output_0" in n.output]
        scalar,=[n for n in g.node if mul.input[1] in n.output]
        if scalar.op_type!="Constant" or nh.to_array(scalar.attribute[0].t).item()!=.125:
            raise ValueError("unexpected Q scale")
        scales[:384]/=8
        init[p+"scale"].CopyFrom(nh.from_array(scales,p+"scale"))
        bias=np.concatenate((qb/8,np.zeros_like(qb),vb))
        outs=[r+"Mul_output_0",r+"k_proj/MatMul_output_0",r+"v_proj/Add_output_0"]
        for name in ("q_proj/Add_output_0","v_proj/Add_output_0","Mul_output_0"):
            replace_node(g,r+name,[])
        replace_node(g,r+"q_proj/MatMul_output_0",[
            h.make_node("Add",[p+"value",param(g,p+"bias",bias)],[p+"biased"]),
            h.make_node("Split",[p+"biased"],outs,axis=-1)])
        remove.update([v+"q_proj.bias",v+"v_proj.bias"])
        for n in g.node:
            if n.op_type!="Reshape" or not n.output[0].startswith(r+"Reshape"):
                continue
            name=n.output[0].removeprefix(r)
            shape={"Reshape_3_output_0":(0,6,400,64),"Reshape_4_output_0":(0,400,384)}.get(name,(0,400,6,64))
            if shape not in constants:
                constants[shape]=param(g,"attention.shape."+str(len(constants)),np.asarray(shape,np.int64))
            n.input[1]=constants[shape]
        if strided:
            # [time,batch,heads,dim] needs no copy at batch one. FusedMatMul
            # treats its first dimension as the sequence, including in larger batches.
            for name in ("Transpose_output_0","Transpose_2_output_0"):
                n,=[n for n in g.node if r+name in n.output]
                n.attribute[0].ints[:]=[1,0,2,3]
            replace_node(g,r+"MatMul_output_0",[
                h.make_node("FusedMatMul",[r+"Transpose_output_0",r+"Transpose_2_output_0"],
                            [r+"MatMul_output_0"],domain="com.microsoft",transB=1,transBatchA=1,transBatchB=1)])
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name in remove:
            del g.initializer[i]


def skip_normalizations(g):
    """Return both the sum and normalized vector, preserving the residual connections."""
    prev={v:n for n in g.node for v in n.output}
    for n in list(g.node):
        if n.op_type!="LayerNormalization" or not n.output[0].startswith("/encoder/"):
            continue
        a=prev[n.input[0]]
        if a.op_type!="Add":
            continue
        eps=next(v.f for v in n.attribute if v.name=="epsilon")
        fused=h.make_node("SkipLayerNormalization",[*a.input,*n.input[1:]],
                          [n.output[0],"","",a.output[0]],domain="com.microsoft",epsilon=eps)
        replace_node(g,n.output[0],[])
        replace_node(g,a.output[0],[fused])


def zero_products(g):
    """The exact silence log-mel value is -1.5. Products with its centered form are zero.

    Keep the trained microphone-dependent convolution stack and return its actual
    echo score even when the host explicitly requests the raw silent-reference score.
    """
    sw,=[n for n in g.node if "echo" in n.output]
    a,=[v.g for v in sw.attribute if v.name=="then_branch"]
    names=["/echo/Concat_40_output_0","short.direct","duplex.match","duplex.tail"]
    dims=[["batch",41,300],["batch"],["batch",1],["batch",1]]
    take=set(names)
    inside=[]
    for n in reversed(a.node):
        if set(n.output)&take and n.op_type not in ("Constant","Slice"):
            inside.append(n)
            take.update(n.input)
    moved={v for n in inside for v in n.output}
    rest=[n for n in a.node if not set(n.output)&moved]
    if any(v in moved and v not in names for n in rest for v in n.input):
        raise ValueError("echo graph has shared dependencies")
    for n in inside:
        for i,k in enumerate(n.output):
            if k in names:
                n.output[i]=k+".full"
    full=h.make_graph(inside[::-1],"calculated",[],[h.make_tensor_value_info(n+".full",T.FLOAT,d)
                      for n,d in zip(names,dims)])
    init=[nh.from_array(np.asarray([41,300],np.int64),"blank.lag_size"),
          nh.from_array(np.asarray([1],np.int64),"blank.axis")]
    blank=h.make_graph([
        h.make_node("Shape",["/Slice_2_output_0"],["blank.shape"],start=0,end=1),
        h.make_node("Concat",["blank.shape","blank.lag_size"],["blank.sizes"],axis=0),
        h.make_node("ConstantOfShape",["blank.sizes"],["blank.lag"]),
        h.make_node("ConstantOfShape",["blank.shape"],["blank.direct"]),
        h.make_node("Unsqueeze",["blank.direct","blank.axis"],["blank.match"]),
        h.make_node("Identity",["blank.match"],["blank.tail"]),
    ],"zero_products",[],[h.make_tensor_value_info("blank."+n,T.FLOAT,d)
       for n,d in zip(("lag","direct","match","tail"),dims)],initializer=init)
    param(a,"known.blank",np.array(-1.5,"f"))
    cond=[h.make_node("ReduceMax",["history.ref_max"],["blank.high"],keepdims=0),
          h.make_node("ReduceMin",["history.ref_min"],["blank.low"],keepdims=0),
          h.make_node("Equal",["blank.low","known.blank"],["blank.amin"]),
          h.make_node("Equal",["blank.high","known.blank"],["blank.amax"]),
          h.make_node("And",["blank.amin","blank.amax"],["blank.all"]),
          h.make_node("If",["blank.all"],names,then_branch=blank,else_branch=full)]
    pos=next(i for i,n in enumerate(rest) if "/echo/Concat_41_output_0" in n.output)
    del a.node[:]
    a.node.extend(rest[:pos]+cond+rest[pos:])


def optimize(m,*,strided=False,skip=True):
    if "com.microsoft" not in {v.domain for v in m.opset_import}:
        m.opset_import.append(h.make_opsetid("com.microsoft",1))
    zero_products(m.graph)
    attention(m.graph,strided=strided)
    if skip:
        skip_normalizations(m.graph)
    onnx.checker.check_model(m,full_check=True)
    return m
