"""Pack the second-read weight edit into a standalone development copy of Full.

The prior state is local to one caller pause. The default has no state,
hence zero adjustment. Never apply on a one-read host or a different clock.
"""
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as DT
import onnxruntime as ort
from cuewise import Cuewise
from . import turn_pair as P, turn_release_build as B
from .integrity import sha

MODEL = P.OUT/"cuewise-full-pair.onnx"
PREVIOUS = "prior_pause_state"
STATE = "pause_state"
SHIFT = "second_read_shift_ms"


def parameters():
    import turn_pair_check as check
    report = json.loads((P.OUT/"result.json").read_text())
    if report["source"]!=sha(check.__file__) or report["fit"]!=sha(P.OUT/"paired.npz"):
        raise ValueError("selection changed")
    f = check.load()
    low,high = check.calibration(f)
    (k,later,late),(k2,sooner,early) = report["rule"]
    if k!=k2 or low[later,k]>=high[sooner,k]:
        raise ValueError("invalid margin limits")
    j,risk,extra = check.HEADS[k]
    w = f["w"][:,:,j] @ np.array([1.,-risk,-extra])
    return w.astype("f"),(low[later,k],high[sooner,k],late,early)


def extend(graph,w,settings):
    lo,hi,later,sooner = settings
    def const(name,x,dtype=np.float32):
        key = "pair."+name
        graph.initializer.append(nh.from_array(np.asarray(x,dtype),key))
        return key

    def op(kind,key,*args,**attrs):
        name = key if key in (STATE,SHIFT) else "pair."+key
        graph.node.append(h.make_node(kind,list(args),[name],name=name,**attrs))
        return name

    graph.input.append(h.make_tensor_value_info(PREVIOUS,DT.FLOAT,[None,450]))
    graph.initializer.append(nh.from_array(np.zeros((1,450),"f"),PREVIOUS))
    axis = const("axis",[1],np.int64)
    def take(src,start,end,name):
        return op("Slice",name,src,const(name+"_start",[start],np.int64),
                  const(name+"_end",[end],np.int64),axis)

    p = op("Unsqueeze","probability","end_of_turn",axis)
    prob = op("Clip","clipped",p,const("eps",1e-6),const("high",1-1e-6))
    logit = op("Log","logit",op("Div","odds",prob,op("Sub","rest",const("one",1.),prob)))
    stats = op("Concat","stats",p,op("Clip","bounded",logit,const("min",-5.),const("max",5.)),axis=1)
    hidden = op("Concat","hidden",B.P.POOL,B.P.FINISH_HIDDEN,axis=1)
    op("Concat",STATE,hidden,stats,axis=1)
    # A missing state broadcasts over the batch. The final probability
    # test ensures the zero default cannot revise any deadline.
    prior = op("Expand","broadcast",PREVIOUS,op("Shape","shape",STATE))
    change = op("Sub","delta",hidden,take(prior,0,448,"old"))
    x = op("Concat","x",hidden,change,op("Abs","abs",change),
           take(prior,448,450,"previous_scores"),stats,axis=1)
    margin = op("Gemm","margin",x,const("weights",w[:-1,None]),const("bias",w[-1:]))
    zero = const("zero",0.)
    gain = op("Where","gain",op("GreaterOrEqual","fast",margin,const("upper",hi)),
              const("earlier",-sooner),zero)
    shift = op("Where","shift",op("LessOrEqual","slow",margin,const("lower",lo)),
               const("later",later),gain)
    has_prior = op("Greater","valid",take(prior,448,449,"previous_finish"),zero)
    op("Where",SHIFT,has_prior,shift,zero)
    graph.output.extend([h.make_tensor_value_info(STATE,DT.FLOAT,["batch",450]),
                         h.make_tensor_value_info(SHIFT,DT.FLOAT,["batch",1])])


def build():
    if sha(B.SOURCE)!=B.PARENT:
        raise ValueError("wrong parent model")
    model = onnx.load(B.SOURCE)
    extend(model.graph,*parameters())
    model.metadata_props.add(key="cuewise.pair",value=json.dumps(dict(
        status="development-only",profile="general",source=B.PARENT,first_ms=224,second_ms=480,
        min_ms=480,max_ms=800,timeout_ms=1500,slope=3.,threshold=.81,max_hold_ms=0,
        use="Pass pause_state from the first read only to the second read of the same pause. "
        "If reply_after_ms <= 800 add second_read_shift_ms to max(480,reply_after_ms) and clamp to [480,800].")))
    onnx.checker.check_model(model,full_check=True)
    return model


def main():
    from wide_fast_probe import inputs
    ort.set_default_logger_severity(3)
    data = build().SerializeToString()
    if not MODEL.exists():
        with MODEL.open("xb") as f:
            f.write(data)
    if MODEL.read_bytes()!=data:
        raise ValueError("different graph at destination")
    original = Cuewise.load(B.SOURCE,threads=3)
    new = Cuewise.load(MODEL,threads=3)
    if original._outputs+[STATE,SHIFT]!=new._outputs or original.languages!=new.languages:
        raise ValueError("contract changed")
    for i,feed in enumerate(inputs(24)):
        expected = original._session.run(None,feed)
        cold = new._session.run(None,feed)
        if cold[-1].any():
            raise ValueError("nonzero shift without a previous read")
        warm = new._session.run(None,dict(feed,prior_pause_state=cold[-2]))
        for out in (cold,warm):
            for name,a,b in zip(original._outputs,expected,out[:-2],strict=True):
                if a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
                    raise ValueError("different "+name)
    result = dict(graph=sha(MODEL),parent=B.PARENT,code=sha(__file__),windows=i+1,
                  original=original._outputs,languages=len(original.languages))
    (P.OUT/"build.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
