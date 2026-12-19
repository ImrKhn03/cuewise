import sys
from pathlib import Path
import numpy as np
import pytest

from model.duplex_fit import fit, design, base
from model.fresh_calls import eligible, speakers
from model.repeated import Replay, describe

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eval"))
from confirm_timers import matched


def test_mean_matching_penalizes_ends_lost_at_exact_timer_boundary():
    d = Replay(np.array([.5,.55,.8,1.,np.inf]), np.array([True,False,False,True,True]),
               np.empty((5,0,0)), np.array(["a","a","b","b","c"]))
    choices = [describe(d, np.full(5, i)) for i in range(200,1501)]
    for mean in (490,700,950,1300):
        actual = matched(d,mean)
        closest = min(range(len(choices)),key=lambda j:abs(choices[j]["mean_ms"]-mean))
        assert actual == dict(wait_ms=closest+200, **choices[closest])
    assert choices[300]["missed"] == 1
    assert choices[600]["cuts"] == 0


def test_new_speaker_filter_requires_two_unseen_ids_and_no_task_profile_match():
    a = dict(channel=0, speaker_id="a", job="developer", gender="x")
    b = dict(channel=1, speaker_id="b", job="painter", gender="x")
    pair = {"speakers":[b,a]}
    assert speakers(pair) == ("a","b")
    assert eligible(pair,set(),[])
    assert not eligible(pair,{"a"},[])
    assert not eligible(pair,set(),[dict(job="Developer",gender="x")])
    assert not eligible({"speakers":[a,a]},set(),[])


def test_residual_can_separate_new_labels_without_nonfinite_weights():
    rng = np.random.default_rng(8)
    data = {k: rng.normal(size=(80,n)) for k,n in
            [("room",96),("floor",64),("logits",3),("match",41),("tail",41),("raw",1)]}
    data["truth"] = data["floor"][:,:1] > 0
    assert design(data).shape == (80,166)
    for task in (True, False):
        w, b = fit(data, task, .01)
        assert np.isfinite(w).all() and np.isfinite(b)
        pred = base(data, task) + design(data) @ w + b
        assert ((pred >= 0) == data["truth"][:,0]).mean() > .9


def test_residual_builder_rejects_bad_parameters():
    from model.duplex_build import attach
    with pytest.raises(ValueError,match="invalid duplex"):
        attach(None,np.zeros((166,3)),np.ones(2))
    with pytest.raises(ValueError,match="invalid duplex"):
        attach(None,np.full((166,2),np.nan),np.ones(2))
