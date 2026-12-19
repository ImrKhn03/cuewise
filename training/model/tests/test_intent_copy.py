"""Frozen donor transfer and runtime regression checks."""
import numpy as np
import onnxruntime as ort
import pytest

from cuewise import Cuewise
from cuewise._intent import residual
from model.intent_build import TRIAL
from model.intent_copy import PARENT, SOURCE, compare, donor, window
from model.intent_select import logit


def test_reference_suppression_with_causal_lags_and_short_buffers():
    rng = np.random.default_rng(740)
    agent = rng.standard_normal(42000).astype("f")*.05
    caller = rng.standard_normal(42000).astype("f")*.01
    for lag in (0, 960, 3200, 5600, 6400):
        echo = np.pad(agent, (lag,0))[:len(agent)]*.8
        clean = residual(echo+caller,agent)
        assert clean.shape==(16000,)
        assert np.isfinite(clean).all()
        assert np.linalg.norm(clean-caller[-16000:]) < .4*np.linalg.norm(echo[-16000:])
    np.testing.assert_array_equal(residual(caller, np.zeros_like(agent)),caller[-16000:])
    np.testing.assert_array_equal(residual(caller[:500],agent[:0]),window(caller[:500])[0])
    np.testing.assert_array_equal(residual(np.zeros(500),agent),np.zeros(16000))


@pytest.mark.skipif(not SOURCE.exists() or not PARENT.exists(),reason="local donor required")
def test_vectorized_intent_matches_streaming_frames():
    assert compare()["max_error"] < 1e-5


@pytest.mark.skipif(not all(p.exists() for p in (PARENT,TRIAL,SOURCE)),reason="local transfer required")
def test_graft_equals_frozen_logit_rule_and_leaves_other_outputs_alone():
    old,new = [Cuewise.load(p,threads=2) for p in (PARENT,TRIAL)]
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    net=ort.InferenceSession(donor().SerializeToString(),opts,providers=["CPUExecutionProvider"])
    mic,ref=np.random.default_rng(7).normal(0,.03,(2,128000)).astype("f")
    assert new._outputs==old._outputs and new.policy==old.policy and new._intent_pcm
    for t in (None,300,499,501,500):
        for playback,speaking in ((ref,True),(None,True),(ref,False),(ref*0,True)):
            kw=dict(agent_audio=playback,agent_speaking=speaking,overlap_ms=t)
            a,b=[m.predict(mic,**kw) for m in (old,new)]
            active=t==500 and speaking and playback is ref
            for k,v in a.as_dict().items():
                if k=="inference_ms" or (active and k in ("barge_in","backchannel","action")):
                    continue
                assert b.as_dict()[k]==v,k
            if active:
                pred=net.run(None,{"chunk":window(residual(mic,ref)[-8000:])})[0]
                p=pred[0,-25:,2:4].sum(1).max()
                expected=1/(1+np.exp(-logit(a.barge_in)-1.5*(logit(float(p))-1.)))
                assert abs(b.barge_in-expected)<1e-5
                assert a.barge_in!=b.barge_in
    assert old.voice_activity(mic)==new.voice_activity(mic)
    for x in (mic[-16000:],np.pad(mic[-48000:],(80000,0))):
        np.testing.assert_array_equal(old._run(x,ref,timed_overlap=True)["barge_in"],
                                      new._run(x,ref,timed_overlap=True)["barge_in"])
