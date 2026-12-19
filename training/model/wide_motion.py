"""A causal, moving-room comparison of the existing log-mel inputs.

All features run inside the playback branch of the same ONNX graph. No other
audio, speaker identity or external processing is required by the runtime.
"""
import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort

from .live_ops import Ops,tensor

STEPS=4
DURATION=40
N=STEPS*DURATION
LAG=60
BANDS=16
WIDTH=12+10*7


def attach(g):
    """One microphone/reference pair; gate outside this block at batch size one."""
    s=Ops("movement",g)
    op=s.op
    eps=s.param("epsilon",1.e-6)
    def reshape(key,x,shape):
        return op(key,"Reshape",x,s.index(key+"_dims",shape))
    def mean(k,x,dims,keep=0):
        return op(k,"ReduceMean",x,axes=dims,keepdims=keep)
    def sq(k,x):
        return op(k,"Mul",x,x)
    def scale(k,x,axes):
        ms=mean(k+".energy",sq(k+".square",x),axes,1)
        norm=op(k+".norm","Sqrt",op(k+".power","Add",ms,eps))
        return op(k+".unit","Div",x,norm)
    def centered(k,x,axis):
        return op(k,"Sub",x,mean(k+".avg",x,axis,1))
    def positive(k,x):
        return op(k,"Relu",x)
    def band(k,name,length):
        # Average neighbouring frequency bins and retain the order of the
        # time samples. Do not normalize the channels against one another.
        raw=s.cut(k+".slice",name,2,-length,800)
        raw=reshape(k+".split",raw,[BANDS,80//BANDS,length])
        raw=op(k+".spectra","Transpose",mean(k+".mean",raw,[1]),perm=[1,0])
        return raw
    x=band("mic","input_features",N)
    y=band("play","agent_features",N+LAG)
    def shape(k,z):
        rel=centered(k+".rel",z,[1])
        # Suppress a fixed channel colour while keeping evolving speech cues.
        return scale(k,centered(k+".delta",rel,[0]),[1])
    a=shape("mic",x)
    b=shape("far",y)
    # A matrix product scores all delay hypotheses. Keep only pairings where
    # playback was at or before the microphone frame.
    corr=op("pair","MatMul",a,op("far.t","Transpose",b,perm=[1,0]))
    layout=np.arange(N)[:,None]*(N+LAG+1)+np.arange(LAG+1)
    scores=op("local","Gather",reshape("flat",corr,[-1]),s.index("shifts",layout.reshape(STEPS,DURATION,-1)),axis=0)
    summary=mean("chunks",scores,[1])
    average=mean("trace",summary,[0])
    index=op("lag","ArgMax",average,axis=0,keepdims=0)
    at=op("aligned","Gather",summary,index,axis=1)
    best=op("best","ReduceMax",summary,axes=[1],keepdims=0)
    loc=op("local.lags","ArgMax",summary,axis=1,keepdims=0)
    travel=op("travel","Abs",op("offset","Sub",op("dir","Cast",loc,to=onnx.TensorProto.FLOAT),
                                               op("mid","Cast",index,to=onnx.TensorProto.FLOAT)))
    indices=op("steps","Add",index,s.index("times",np.arange(N)))
    q=op("aligned.ref","Gather",y,indices,axis=0)
    # Center log energies in both channels. Estimate one gain per frequency
    # band and pool errors separately in each 400 ms interval.
    av=centered("mic.channel",x,[0])
    ref=centered("ref.channel",q,[0])
    both=op("colors","Sub",av,ref)
    # Small delays and room tails can shift peaks by a few frames.
    envelope=op("channels","Transpose",y,perm=[1,0])
    envelope=op("history","MaxPool",reshape("as.signal",envelope,[1,BANDS,N+LAG]),
                kernel_shape=[7],strides=[1],pads=[6,0])
    delay=op("past","Gather",reshape("back",envelope,[BANDS,N+LAG]),indices,axis=1)
    shifted=op("delay","Transpose",delay,perm=[1,0])
    excess=positive("unknown",op("difference","Sub",av,centered("smoothed",shifted,[0])))
    def channel(k,z):
        return reshape(k,mean(k+".energy",z,[1]),[STEPS,DURATION])
    def blocks(k,z):
        return reshape(k,z,[STEPS,DURATION*BANDS])
    def agreement(k,p,r):
        prod=op(k+".similar","Mul",scale(k+".p",p,[1]),scale(k+".r",r,[1]))
        return mean(k,prod,[1])
    def normalize(k,x):
        return op(k,"Mul",x,s.param(k+".gain",1./BANDS))
    mean_x=channel("loud",av)
    mean_q=channel("expected",ref)
    timed=op("diff","Sub",mean_x,mean_q)
    dif=op("mismatch","Abs",timed)
    dynamic=op("wrong","Abs",both)
    local_mic=reshape("seg.mic",av,[STEPS,DURATION,BANDS])
    local_far=reshape("seg.far",ref,[STEPS,DURATION,BANDS])
    local_a=blocks("local.a",centered("centered.a",local_mic,[1]))
    local_b=blocks("local.b",centered("centered.b",local_far,[1]))
    local_diff=op("segment.error","Abs",op("segment.delta","Sub",local_a,local_b))
    # 12 lag comparisons plus 10 groups with the four segment scores,
    # average, minimum and maximum. Dynamics share one set of projections.
    vectors=[
        agreement("match",blocks("mic.blocks",av),blocks("ref.blocks",ref)),
        agreement("short",local_a,local_b),
        agreement("loudness",mean_x,mean_q),
        mean("delta.abs",dif,[1]),
        op("delta.max","ReduceMax",dif,axes=[1],keepdims=0),
        mean("color.abs",blocks("channels.abs",dynamic),[1]),
        mean("error.abs",local_diff,[1]),
        mean("excess.avg",blocks("extra.flat",excess),[1]),
        op("excess.peak","ReduceMax",channel("extra",excess),axes=[1],keepdims=0),
        op("loudest","ReduceMax",mean_x,axes=[1],keepdims=0),
    ]
    rows=reshape("grid",op("combined","Concat",*vectors,axis=0),[len(vectors),STEPS])
    lo=op("minimum","ReduceMin",rows,axes=[1],keepdims=0)
    hi=op("maximum","ReduceMax",rows,axes=[1],keepdims=0)
    slopes=op("motion","Mul",travel,s.param("duration",1./LAG))
    out=op("packed","Concat",normalize("similarity",at),normalize("local.match",best),slopes,
           "movement.combined",lo,hi,mean("averages",rows,[1]),axis=0)
    return reshape("features",out,[1,WIDTH])


def create():
    g=h.make_graph([],"movement",[
        tensor("input_features",[1,80,800]),tensor("agent_features",[1,80,800])],[])
    g.output.append(tensor(attach(g),[1,WIDTH]))
    model=h.make_model(g,opset_imports=[h.make_opsetid("",17)],ir_version=8)
    onnx.checker.check_model(model,full_check=True)
    return model


def session():
    so=ort.SessionOptions()
    so.log_severity_level=3
    so.intra_op_num_threads=1
    so.inter_op_num_threads=1
    return ort.InferenceSession(create().SerializeToString(),so,providers=["CPUExecutionProvider"])


def features(engine,mic,ref):
    value,=engine.run(None,{"input_features":mic,"agent_features":ref})
    if value.shape!=(1,WIDTH) or not np.isfinite(value).all():
        raise ValueError("invalid motion estimate")
    return value[0]
