"""Candidate-preserving graph rewrites. Each variant must pass exact numerical checks."""
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from .pack_full import replace_node
from .live_ops import producing


def constants(g):
    """Materialize two symmetric per-column quantized weights once for dense CPU GEMM."""
    parameters={v.name:v for v in g.initializer}
    nodes=[n for n in g.node if n.op_type=="DequantizeLinear"]
    if len(nodes)!=2:
        raise ValueError("unexpected dequantization layout")
    for node in nodes:
        q,s,z=[nh.to_array(parameters[p]) for p in node.input]
        if (q.shape!=(1536,384) or s.shape!=(384,) or z.shape not in ((384,),())
                or s.dtype!=np.float32 or not np.isfinite(s).all()
                or not any(v.name=="axis" and v.i==1 for v in node.attribute)):
            raise ValueError("unexpected expansion")
        if any(sum(p in n.input for n in g.node)!=1 for p in node.input):
            raise ValueError("shared initializer")
        w=(q.astype("f")-z.astype("f"))*s
        g.initializer.append(nh.from_array(w,node.output[0]))
        for key in node.input:
            g.initializer.remove(parameters[key])
        g.node.remove(node)


def attend(g,packed=False):
    """Run each already projected set of Q/K/V tensors with a single attention operator.

    The query projection already carries the factor 1/sqrt(64). Require a
    scale of one. Remove the previous per-head expression only if its tensors
    have no other consumers.
    """
    for i in range(4):
        r=f"/encoder/layers.{i}/self_attn/"
        p=f"packed.{i}."
        outputs=[r+x for x in ("Mul_output_0","k_proj/MatMul_output_0","v_proj/Add_output_0")]
        node=producing(g,outputs[0])
        if node.op_type!="Split" or list(node.output)!=outputs or list(node.input)!=[p+"biased"]:
            raise ValueError("wrong projection layout")
        last=r+"Reshape_4_output_0"
        nodes=[]
        needed={last}
        stop=set(outputs)
        for n in reversed(g.node):
            if set(n.output)&needed and n.op_type in ("Reshape","Transpose","MatMul","FusedMatMul","Softmax"):
                nodes.append(n)
                needed.update(k for k in n.input if k not in stop and not k.startswith("attention.shape."))
        if len(nodes)!=12:
            raise ValueError("incomplete attention chain "+str(len(nodes)))
        lost={k for n in nodes for k in n.output if k!=last}
        if any(lost.intersection(n.input) for n in g.node if n not in nodes):
            raise ValueError("attention output is shared")
        for n in nodes:
            if last not in n.output:
                g.node.remove(n)
        if packed:
            # The new packed order is [head, qkv, dim]. Permute all channel
            # parameters identically before fusing the QKV split and transpose.
            tensors={v.name:v for v in g.initializer}
            order=np.arange(1152).reshape(3,6,64).transpose(1,0,2).flatten()
            for k in ("quantized","zero_point","bias","scale"):
                t=tensors[p+k]
                v=nh.to_array(t)
                if v.shape[-1]!=1152:
                    raise ValueError("unexpected packed channel order")
                t.CopyFrom(nh.from_array(np.ascontiguousarray(v[...,order]),p+k))
            s=p+"qkv_shape"
            g.initializer.append(nh.from_array(np.array([0,400,6,3,64],np.int64),s))
            replace_node(g,outputs[0],[h.make_node("Reshape",[p+"biased",s],[p+"qkv"])])
            inputs=[p+"qkv"]
        else:
            inputs=outputs
        replace_node(g,last,[h.make_node("MultiHeadAttention",inputs,[last],domain="com.microsoft",
                                         name=p+"attention",num_heads=6,scale=1.)])


def strided_value(g):
    for i in range(4):
        root=f"/encoder/layers.{i}/self_attn/"
        t=producing(g,root+"Transpose_1_output_0")
        n=producing(g,root+"MatMul_1_output_0")
        if (t.op_type!="Transpose" or list(t.attribute[0].ints)!=[0,2,1,3]
                or n.op_type!="MatMul" or n.input[1]!=t.output[0]):
            raise ValueError("unknown value projection")
        t.attribute[0].ints[:]=[1,0,2,3]
        n.CopyFrom(h.make_node("FusedMatMul",list(n.input),list(n.output),domain="com.microsoft",transBatchB=1))


def integer_convolution(g,fused):
    """Pack three adjacent quantized frames as one row, preserving zero padding.

    The dot product order may change inside an int32 accumulator. The worst
    possible sum, 1152 * 255 * 128, is still well inside the signed range.
    Keep the time-major layout between convolutions to avoid two transposes.
    """
    params={v.name:v for v in g.initializer}
    def add(key,data):
        g.initializer.append(nh.from_array(np.ascontiguousarray(data),key))
        return key
    for i,width in enumerate((80,384),1):
        prefix=f"frames.{i}."
        y=f"/encoder/conv{i}/Conv_output_0"
        n=producing(g,y+"_output_quantized")
        attr={a.name:h.get_attribute_value(a) for a in n.attribute}
        x,w,zero,zp=n.input
        q=nh.to_array(params[w])
        if (n.op_type!="ConvInteger" or q.shape!=(384,width,3)
                or np.any(nh.to_array(params[zp])) or q.dtype!=np.int8
                or attr!={"dilations":[1],"group":1,"kernel_shape":[3],"pads":[1,1],"strides":[i]}):
            raise ValueError("unrecognized quantized convolution")
        weight=add(prefix+"weight",q.transpose(2,1,0).reshape(3*width,384))
        pad=add(prefix+"border",np.array([0,1,0,0,1,0],np.int64))
        frames=add(prefix+"indices",np.arange(0,800,i,dtype=np.int64)[:,None]+np.arange(3))
        shape=add(prefix+"size",np.array([0,800//i,width*3],np.int64))
        nodes=[]
        if i==1:
            nodes.append(h.make_node("Transpose",[x],[prefix+"time"],perm=[0,2,1]))
            x=prefix+"time"
        nodes.extend([
            h.make_node("Pad",[x,pad,zero],[prefix+"padded"]),
            h.make_node("Gather",[prefix+"padded",frames],[prefix+"rows"],axis=1),
            h.make_node("Reshape",[prefix+"rows",shape],[prefix+"flat"]),
        ])
        if not fused:
            nodes.append(h.make_node("MatMulInteger",[prefix+"flat",weight,zero,zp],[n.output[0]]))
        else:
            # Force the CPU packed kernel while keeping the bias add separate.
            xscale=zero.removesuffix("zero_point")+"scale"
            wscale=zp.removesuffix("zero_point")+"scale"
            nodes.append(h.make_node("MatMulIntegerToFloat",
                [prefix+"flat",weight,xscale,wscale,zero,zp],[prefix+"acc"],domain="com.microsoft"))
        replace_node(g,n.output[0],nodes)
        bias=producing(g,y)
        if bias.op_type!="Add" or bias.input[0]!=y+"quant_scaled_output":
            raise ValueError("missing bias")
        bias.input[1]=f"model.encoder.conv{i}.bias"
        if fused:
            bias.input[0]=prefix+"acc"
    last="/encoder/Transpose_output_0"
    if list(producing(g,last).attribute[0].ints)!=[0,2,1]:
        raise ValueError("unexpected output layout")
    replace_node(g,last,[h.make_node("Identity",["/encoder/Mul_3_output_0"],[last])])
    # Quantization retained shape annotations from the old channel-major graph.
    # Re-infer these internal tensors without changing the public signatures.
    for v in list(g.value_info):
        if v.name.startswith(("/encoder/conv","/encoder/Mul","/encoder/Div","/encoder/Erf",
                              "/encoder/Add_output","/encoder/Add_1_output")):
            g.value_info.remove(v)


def trim(g):
    """Drop unused shape computations without dropping constants captured by nested graphs."""
    required={v.name for v in g.output}
    for n in reversed(list(g.node)):
        if not any(k in required for k in n.output if k):
            g.node.remove(n)
            continue
        required.update(n.input)
        for attr in n.attribute:
            if attr.type==onnx.AttributeProto.GRAPH:
                required.update(trim(attr.g))
            if attr.type==onnx.AttributeProto.GRAPHS:
                raise ValueError("unsupported graph list")
    supplied={k for n in g.node for k in n.output}|{v.name for v in g.input}
    for v in reversed(list(g.initializer)):
        if v.name in required or v.name in supplied:
            supplied.add(v.name)
        else:
            g.initializer.remove(v)
    return required-supplied-{""}


def optimize(m,options):
    if trim(m.graph):
        raise ValueError("unresolved graph inputs")
    for item in options:
        if item=="dense":
            constants(m.graph)
        elif item in ("mha","packed"):
            attend(m.graph,packed=item=="packed")
        elif item=="value":
            strided_value(m.graph)
        elif item in ("conv","convkernel"):
            integer_convolution(m.graph,item=="convkernel")
        elif item!="trim":
            raise ValueError("unknown optimization")
    if trim(m.graph):
        raise ValueError("missing graph inputs")
    onnx.checker.check_model(m,full_check=True)
    return m
