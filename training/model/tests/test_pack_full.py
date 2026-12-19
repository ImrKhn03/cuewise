from pathlib import Path
import numpy as np
import pytest
import onnx
from onnx import numpy_helper as nh
from model.pack_full import BASE, build
from model.skill_blend import respects


def test_no_pooled_gain_can_override_domain_regression():
    a={"a":{"interruptions":30,"false_stops":1},"b":{"echo_detected":9,"false_echo":2,"veto":1}}
    assert respects(a,a)
    for group,key,diff in (("a","interruptions",-1),("a","false_stops",1),("b","veto",1),
                           ("b","echo_detected",-1),("b","false_echo",1)):
        b={k:v.copy() for k,v in a.items()}
        b[group][key]+=diff
        assert not respects(a,b)


@pytest.mark.skipif(not BASE.exists(),reason="requires local Full export")
def test_exact_column_order_in_each_attention_weight_scale_and_zero_point():
    parent=onnx.load(BASE)
    source={t.name:t for t in parent.graph.initializer}
    packed={t.name:t for t in build().graph.initializer}
    lookup={o:n for n in parent.graph.node for o in n.output}
    for layer in range(4):
        for j,letter in enumerate("qkv"):
            name=f"/encoder/layers.{layer}/self_attn/{letter}_proj/MatMul_output_0"
            for _ in range(2):
                name=lookup[name].input[0]
            key=lookup[name].input[1].removesuffix("quantized")
            for suffix in ("quantized","scale","zero_point"):
                value=nh.to_array(packed[f"packed.{layer}.{suffix}"])
                np.testing.assert_array_equal(value[...,384*j:384*(j+1)],nh.to_array(source[key+suffix]))


MODEL=Path("runs/full-v094/timed/cuewise-full.onnx")


@pytest.mark.skipif(not MODEL.exists(),reason="requires packed graph")
def test_optional_reference_branch_cannot_suppress_real_playback():
    from cuewise import Cuewise, runtime
    model=Cuewise.load(MODEL,threads=2)
    x=np.random.default_rng(0).normal(0,.1,32000).astype("f")
    raw=model.predict(x)
    fast=model.predict(x,raw_echo_when_silent=False)
    assert raw.echo is not None and fast.echo is None
    for k,v in raw.as_dict().items():
        if k not in ("echo","inference_ms"):
            assert fast.as_dict()[k]==v
    assert model.predict(x,agent_audio=x,raw_echo_when_silent=False).echo==1.
    mel=runtime.features(x)
    feeds={"input_features":mel,"agent_features":mel,"raw_echo_when_silent":np.asarray(False)}
    assert model._session.run(["echo"],feeds)[0].item()==1.


@pytest.mark.skipif(not MODEL.exists(),reason="requires packed graph")
def test_timed_read_requires_valid_onset_and_reference():
    from cuewise import Cuewise
    model=Cuewise.load(MODEL,threads=2)
    x,ref=np.random.default_rng(486).normal(0,.1,(2,128000)).astype("f")
    for invalid in (True,-1,500.4,"500"):
        with pytest.raises(ValueError,match="overlap_ms"):
            model.predict(x,agent_audio=ref,agent_speaking=True,overlap_ms=invalid)
    for playback,speaking in ((ref,False),(None,True),(np.zeros_like(ref),True),(ref,True)):
        args=dict(agent_audio=playback,agent_speaking=speaking)
        old=model.predict(x,**args)
        assert model.predict(x,overlap_ms=300,**args).barge_in==old.barge_in
        timed=model.predict(x,overlap_ms=500,**args)
        assert timed.echo==old.echo
        assert (timed.barge_in!=old.barge_in)==(speaking and playback is ref)


@pytest.mark.skipif(not MODEL.exists(),reason="requires packed graph")
def test_muted_prefix_and_short_clip_use_the_same_history_guard():
    from cuewise import Cuewise
    model=Cuewise.load(MODEL,threads=2)
    rng=np.random.default_rng(713)
    tail=rng.normal(0,.03,48000).astype("f")
    playback=rng.normal(0,.04,128000).astype("f")
    muted=np.pad(tail,(80000,0))
    short=model._run(tail,playback)
    full=model._run(muted,playback)
    timed=model._run(muted,playback,timed_overlap=True)
    for key in model._outputs:
        np.testing.assert_array_equal(short[key],full[key],err_msg=key)
        np.testing.assert_array_equal(full[key],timed[key],err_msg=key)
