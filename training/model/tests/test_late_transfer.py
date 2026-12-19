from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from cuewise import Cuewise, vad
from cuewise._intent import residual
from model.intent_copy import SOURCE, state, window
from model.intent_select import logit
from model.late_transfer import DEST, PARENT, scorer, curves


def test_optional_room_guard_still_hears_new_caller():
    rng = np.random.default_rng(952)
    r = rng.integers(-6000,6000,16000,dtype="<i2")
    x = np.pad(r.astype(float)*.55,(910,0))[:16000]
    x += rng.normal(0,600,16000)
    ref = r.tobytes()
    mic = x.astype("<i2").tobytes()
    assert not vad.playback_match(mic,ref)
    assert vad.playback_match(mic,ref,room_guard=True)
    x[-400:] += rng.normal(0,3900,400)
    assert not vad.playback_match(x.astype("<i2").tobytes(),ref,room_guard=True)
    assert not vad.playback_match(mic,bytes(len(ref)),room_guard=True)


@pytest.mark.skipif(not (SOURCE.exists() and PARENT.exists()),reason="local frozen weights required")
def test_intent_and_activity_are_identical_to_original_stream():
    net=scorer()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    old=ort.InferenceSession(str(SOURCE),opts,providers=["CPUExecutionProvider"])
    x=window(np.random.default_rng(41).normal(0,.12,12800).astype("f"))
    history={v.name:np.zeros(v.shape,"f") for v in old.get_inputs()[2:]}
    outputs=[]
    for j in range(25):
        history.update(chunk=x[:,640*j:640*j+640],bot_state=state()[:,2*j:2*j+2])
        result=dict(zip([o.name for o in old.get_outputs()],old.run(None,history)))
        history={k[:-4]:v for k,v in result.items() if k.endswith("_out")}
        outputs.append(result)
    for key,y in zip(("intent","vad"),net.run(None,{"chunk":x})):
        np.testing.assert_allclose(np.concatenate([r[key] for r in outputs],axis=1),y,rtol=0,atol=1e-5)


@pytest.mark.skipif(not all(p.exists() for p in (DEST,PARENT,SOURCE)),reason="local candidate required")
def test_timed_read_is_opt_in_and_changes_only_two_outputs():
    a,b=[Cuewise.load(p,threads=2) for p in (PARENT,DEST)]
    x,r=np.random.default_rng(18).normal(0,.06,(2,128000)).astype("f")
    assert a.policy==b.policy and len(b._outputs)==11 and a._outputs==b._outputs
    assert a.voice_activity(x)==b.voice_activity(x)
    with pytest.raises(ValueError):
        b.vad(room_guard=1)
    for audio,agent,active,ms in [(x,r,True,t) for t in (None,300,500,799,800,801)]+[
            (x,r,False,800),(x,None,True,800),(x,r*0,True,800),(x[-16000:],r,True,800)]:
        q=dict(agent_audio=agent,agent_speaking=active,overlap_ms=ms)
        l,t=[m.predict(audio,**q) for m in (a,b)]
        triggered=ms==800 and agent is r and active and audio is x
        for k,v in l.as_dict().items():
            if k=="inference_ms" or (triggered and k in ("barge_in","backchannel","action")):
                continue
            assert t.as_dict()[k]==v,k
        if triggered:
            assert t.barge_in!=l.barge_in
            intent,activity=curves(scorer(),residual(x,r))
            z=logit(l.barge_in)+2*logit(float(intent[-20:].max()))+.4*logit(float(activity[-8:].mean()))-4.55
            assert abs(1/(1+np.exp(-z))-t.barge_in)<1e-5
