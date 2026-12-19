"""One eight-second graph. Share the two frozen Pipecat GRUs across all timed reads."""
import numpy as np
import onnx
from onnx import helper as h
from . import intent_transport as T
from .live_ops import Ops,identity,option,producing,rename,store,tensor


def waveform(m,weights,settings):
    g=m.graph
    if len(weights["center"])!=134:
        raise ValueError("expected 133 acoustic features and the parent echo logit")
    rename(g,"echo","playback.original")
    option(g,"echo_pcm_features",np.zeros((1,133),"f"))
    option(g,"wave_request",False)
    ops=Ops("echo.route",g)
    valid=ops.op("paired","And","late.single","ref.signal")
    switch=ops.op("enabled","And",valid,"wave_request")
    b=Ops("acoustic")
    old="playback.original"
    raw=b.logit("prior",old)
    evidence=b.op("features","Concat","echo_pcm_features",b.column("base",raw),axis=1)
    score=b.quadratic("wave",evidence,weights)
    shift=b.op("prior_term","Mul",raw,b.param("mix",settings["blend"]))
    z=b.op("mixed","Add",score,shift)
    z=b.op("diff","Sub",z,b.param("threshold",settings["cut"]))
    z=b.op("scaled","Mul",z,b.param("scale",settings["slope"]))
    p=b.op("calibrated","Sigmoid",z)
    low=b.op("lower","GreaterOrEqual",old,b.param("minimum",settings["low"]))
    high=b.op("upper","Less",old,b.param("maximum",settings["high"]))
    apply=b.op("eligible","And",low,high)
    b.result(b.op("out","Where",apply,p,old))
    g.node.append(h.make_node("If",[switch],["echo"],name="echo.choose",then_branch=b.g,
                              else_branch=identity("acoustic.previous",[old])))


def donor_route(g):
    """Extend the parent's conditional instead of copying the recurrent network twice."""
    option(g,"live_request",False)
    option(g,"intent_request",False)
    option(g,"live_history",np.zeros((32,34),"f"))
    index=next(i for i,n in enumerate(g.node) if "late.adjusted" in n.output)
    node=g.node[index]
    if node.op_type!="If" or list(node.input)!=["late.active"]:
        raise ValueError("unknown donor topology")
    routes={p.name:p.g for p in node.attribute}
    then=routes["then_branch"]
    fallback=routes["else_branch"]
    curves=[("late.intent",[1,50,5]),("late.vad",[1,50]),
            ("late./gru/Transpose_1_output_0",[1,50,192]),("late./gru/Squeeze_output_0",[50,1,192])]
    for i,(name,shape) in enumerate(curves):
        if not any(name in n.output for n in then.node):
            raise ValueError("donor edge missing "+name)
        # Only the selected branch computes recurrent states. A zero constant
        # in the other branch keeps legacy batch and silence handling intact.
        then.output.append(tensor(name,shape))
        key=f"legacy.default.{i}"
        fallback.node.append(h.make_node("ConstantOfShape",[store(fallback,key+".size",shape,np.int64)],[key]))
        fallback.output.append(tensor(key,shape))
    node.output.extend(["shared.intent","shared.voice","shared.gru2","shared.gru1"])
    node.input[0]="timing.donor"
    before=[
        h.make_node("Xor",["overlap_at_500ms","overlap_at_800ms"],["timing.single_read"]),
        h.make_node("Or",["live_request","intent_request"],["timing.request"]),
        h.make_node("And",["late.single","ref.signal"],["timing.paired"]),
        h.make_node("And",["timing.request","timing.single_read"],["timing.valid"]),
        h.make_node("And",["timing.valid","timing.paired"],["timing.active"]),
        h.make_node("Or",["timing.active","late.active"],["timing.donor"])]
    for n in reversed(before):
        g.node.insert(index,n)
    # The learned readout was fitted on the parent's floor probability before
    # its 800 ms correction. Retain that correction for unmodified clients only.
    loc=next(i for i,n in enumerate(g.node) if "history.barge" in n.output)
    if list(g.node[loc].input)!=["history.skip","history.zero","late.adjusted"]:
        raise ValueError("missing original floor policy")
    g.node[loc].input[2]="timing.base"
    g.node.insert(loc,h.make_node("Where",["timing.active","duplex.barge","late.adjusted"],["timing.base"]))


def features(block,g,room):
    simple=("playback.barge","playback.original","playback.ack","turn.parent" if
            any("turn.parent" in n.output for n in g.node) else "end_of_turn",
            "will_continue","sentence_complete","voice_activity")
    values={k:block.column("input."+k,v) for k,v in zip(T.live.SIMPLE,simple,strict=True)}
    for i,key in enumerate(("yes","receipt","negative","take","silence")):
        values[key]=block.op("curve."+key,"Gather","shared.intent",block.index("class."+key,i),axis=2)
    values["floor"]=block.op("curve.floor","Add",values["take"],values["negative"])
    values["ack"]=block.op("curve.ack","Add",values["yes"],values["receipt"])
    values["speech"]="shared.voice"
    mic=block.op("ear","Gather","live_history",block.index("mic_id",0),axis=1)
    acoustic=block.cut("acoustic","live_history",1,1,34)
    near=block.clip("near",block.quadratic("room",acoustic,room,outer=g),0.,1.)
    values["near"]=block.column("response",near,axis=0)
    values["voice"]=block.column("observed",mic,axis=0)
    values["caller"]=block.op("caller","Mul",values["voice"],values["near"])
    pieces=[]
    for i,(key,count,kind,transform) in enumerate(T.COLUMNS):
        tag="f"+str(i)
        raw=values[key]
        if key not in T.live.SIMPLE:
            tail=block.cut(tag+".tail",raw,1,-count,100)
            raw=block.op(tag+".pool","ReduceMean" if kind=="mean" else "ReduceMax",tail,axes=[1],keepdims=1)
        pieces.append(block.logit(tag,raw,6.) if transform=="logit" else raw)
    # [batch,time,hidden] and [time,batch,hidden] from the two donor layers.
    for j,(name,count) in enumerate(T.BLOCKS):
        axis=1 if name=="last" else 0
        hidden="shared.gru2" if axis else "shared.gru1"
        tail=block.cut(f"state{j}",hidden,axis,-count,50)
        pieces.append(block.op(f"recent{j}","ReduceMean",tail,axes=[axis],keepdims=0))
    return block.op("features","Concat",*pieces,axis=1)


def overlap(m,room,fixed,live):
    """Fixed and VAD-estimated timing have different observed onset errors."""
    g=m.graph
    donor_route(g)
    rename(g,"barge_in","playback.barge")
    rename(g,"backchannel","playback.ack")
    b=Ops("overlap")
    z=features(b,g,room)
    coeff=np.column_stack((fixed,live)).astype("f")
    if coeff.shape!=(T.LENGTH+1,4) or np.count_nonzero(coeff[17:len(T.COLUMNS),:2]):
        raise ValueError("invalid fixed or adaptive readout")
    # All four projections share a single recurrent pass at the selected time.
    logits=b.affine("scores",z,coeff[:-1],coeff[-1])
    late=b.op("late","Cast","overlap_at_800ms",to=onnx.TensorProto.INT64)
    offset=b.op("offset","Where","live_request",b.index("adaptive",2),b.index("fixed",0))
    index=b.op("id","Add",late,offset)
    selected=b.op("chosen","Gather",logits,index,axis=1)
    p=b.op("probability","Sigmoid",selected)
    # The other two floor classes keep their conditional odds. Recompute with
    # the original logits to remain stable even at a saturated barge score.
    other=b.op("competing","Gather","duplex.floor_logits",b.index("others",[0,2]),axis=1)
    dist=b.op("distribution","Softmax",other,axis=1)
    ack=b.op("conditional","Gather",dist,b.index("ack_index",0),axis=1)
    back=b.op("ack","Mul",ack,b.op("remaining","Sub",b.param("one",1.),p))
    b.result(p)
    b.result(back)
    g.node.append(h.make_node("If",["timing.active"],["barge_in","backchannel"],name="overlap.select",
                              then_branch=b.g,else_branch=identity("overlap.default",["playback.barge","playback.ack"])))


def attach(m,room,echo,settings,fixed,live):
    waveform(m,echo,settings)
    overlap(m,room,fixed,live)
    meta={v.key:v.value for v in m.metadata_props}
    meta.update({"cuewise.experimental":"full-v0.9.7","cuewise.live":"room_v1",
                 "cuewise.wave_echo":"alignment_v2","cuewise.timed_intent":"shared_v1"})
    h.set_model_props(m,meta)
    onnx.checker.check_model(m,full_check=True)
    return m
