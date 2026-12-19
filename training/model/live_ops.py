"""ONNX graph operations shared by the experimental Cuewise Full readouts."""
import numpy as np
from onnx import helper as h, numpy_helper as nh, TensorProto as T


def tensor(key,dims=("batch",),dtype=T.FLOAT):
    return h.make_tensor_value_info(key,dtype,list(dims))


def store(graph,key,x,dtype=np.float32):
    value=np.asarray(x,dtype)
    if value.dtype.kind=="f" and not np.all(np.isfinite(value)):
        raise ValueError("non-finite weight "+key)
    graph.initializer.append(nh.from_array(value,key))
    return key


def option(graph,key,default):
    if any(item.name==key for item in graph.input):
        raise ValueError("duplicate input "+key)
    value=np.asarray(default)
    kind={np.dtype(np.float32):T.FLOAT,np.dtype(bool):T.BOOL}[value.dtype]
    graph.input.append(tensor(key,value.shape,kind))
    return store(graph,key,value,value.dtype)


def identity(name,inputs,shapes=None):
    shapes=shapes or [("batch",)]*len(inputs)
    outputs=[name+"."+str(i) for i in range(len(inputs))]
    nodes=[h.make_node("Identity",[k],[v]) for k,v in zip(inputs,outputs,strict=True)]
    return h.make_graph(nodes,name,[],[tensor(k,s) for k,s in zip(outputs,shapes,strict=True)])


def producing(g,name):
    return next(n for n in g.node if name in n.output)


def rename(g,name,other):
    node=producing(g,name)
    if any(name in n.input for n in g.node):
        raise ValueError("expected terminal output "+name)
    node.output[list(node.output).index(name)]=other
    return other


class Ops:
    """Names are scoped per branch to avoid shadowing an outer edge."""
    def __init__(self,prefix,graph=None):
        self.prefix=prefix+"."
        self.g=graph if graph is not None else h.make_graph([],prefix,[],[])
        self.made=set()

    def key(self,name):
        if name in self.made:
            raise ValueError("edge already defined "+self.prefix+name)
        self.made.add(name)
        return self.prefix+name

    def op(self,name,kind,*inputs,**kw):
        out=self.key(name)
        self.g.node.append(h.make_node(kind,list(inputs),[out],name=out,**kw))
        return out

    def param(self,name,value,dtype=np.float32):
        return store(self.g,self.key(name),value,dtype)

    def index(self,name,value):
        return self.param(name,value,np.int64)

    def result(self,x,shape=("batch",)):
        self.g.output.append(tensor(x,shape))

    def clip(self,name,x,lo,hi):
        return self.op(name,"Clip",x,self.param(name+".min",lo),self.param(name+".max",hi))

    def logit(self,name,x,bound=None):
        p=self.clip(name+".p",x,1.e-5,1.-1.e-5)
        q=self.op(name+".q","Sub",self.param(name+".one",1.),p)
        z=self.op(name+".z","Log",self.op(name+".odds","Div",p,q))
        return self.clip(name,z,-bound,bound) if bound else z

    def cut(self,name,x,axis,lo,hi):
        return self.op(name,"Slice",x,self.index(name+".start",[lo]),
                       self.index(name+".end",[hi]),self.index(name+".axis",[axis]))

    def column(self,name,x,axis=1):
        return self.op(name,"Unsqueeze",x,self.index(name+".dim",[axis]))

    def vector(self,name,x,axis=1):
        return self.op(name,"Squeeze",x,self.index(name+".dim",[axis]))

    def affine(self,name,x,w,b):
        return self.op(name,"Gemm",x,self.param(name+".weight",w),self.param(name+".bias",b))

    def quadratic(self,prefix,x,params,outer=None):
        """Vectorized centered, absolute and second-order terms from echo_program and room_program."""
        if outer is None:
            outer=self.g
        size=len(params["center"])
        for key,shape in (("center",(size,)),("inverse",(size,)),("linear",(size,)),
                          ("absolute",(size,)),("cross",(size,size)),("bias",())):
            if params[key].shape!=shape:
                raise ValueError("wrong shape "+key)
            store(outer,prefix+"."+key,params[key])
        m=self.op(prefix+".x","Sub",x,prefix+".center")
        u=self.op(prefix+".s","Mul",m,prefix+".inverse")
        z=self.clip(prefix+".z",u,-3.,3.)
        q=self.op(prefix+".sq","Mul",self.op(prefix+".prod","MatMul",z,prefix+".cross"),z)
        q=self.op(prefix+".curve","ReduceSum",q,self.index(prefix+".axis",[1]),keepdims=0)
        linear=self.op(prefix+".linear_term","MatMul",z,prefix+".linear")
        pos=self.op(prefix+".abs","Abs",z)
        v=self.op(prefix+".abs_term","MatMul",pos,prefix+".absolute")
        s=self.op(prefix+".a","Add",linear,v)
        return self.op(prefix+".score","Add",self.op(prefix+".b","Add",s,q),prefix+".bias")
