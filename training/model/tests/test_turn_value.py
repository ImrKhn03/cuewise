"""An early reply must be causal and cannot override the active schedule."""
import numpy as np
import pytest
from model import turn_value as M, turn_history as H, turn_credit_build as B
import turn_credit as C
import turn_credit_check as Check
import turn_value as V


def test_zero_benefit_on_inevitable_cuts_and_boundary_at_resumption():
    end = np.array([False,False,True,True])
    pause = np.array([600,500,800,500])
    actual = M.advantage(end,pause,200,np.full((4,1),500.),np.array([1000.]),np.array([500.]))
    np.testing.assert_array_equal(actual[:,0],[0,-1000,300,1800])


def test_no_read_after_speech_or_revision_of_an_earlier_decision():
    m = np.array([[1,-1,-1,1],[-1,np.nan,np.nan,np.nan],[-1,1,-1,-1]])
    np.testing.assert_array_equal(M.decide(m[:,:,None],V.TIMES,1504)[:,0],[224,1504,480])


def test_pooled_and_finish_features_never_require_a_continuation_probability():
    x = np.zeros((2,4,448))
    p = np.array([[0.,.2,.5,1.]]*2)
    z = M.features(x,p)
    assert z.shape==(2,4,450) and np.isfinite(z).all()
    np.testing.assert_array_equal(z[:,:,-2],p)


def test_history_uses_complete_frames_only():
    pcm = np.zeros(128000,dtype=np.float32)
    level = H.energy(pcm)
    np.testing.assert_array_equal(H.energy(np.r_[pcm,np.ones(319)]),level)
    values = H.history(np.stack([level,level]))
    assert values.shape==(2,73) and np.isfinite(values).all()
    with pytest.raises(ValueError):
        H.history(level[:-1])


def test_training_and_unlabelled_regression_checks_are_individual():
    d = V.Calls(None,None,np.array([400,400,400]),np.zeros(3),np.array([400,400,400]),
                np.array([0,-1,1]),None)
    new = np.full((3,3),400.)
    np.fill_diagonal(new,320.)
    bad, benefit = C.gains(d,np.full(3,400.),new,True)
    assert bad.tolist()==[True,True,False]
    assert benefit.tolist()==[0,0,1184]


@pytest.mark.skipif(not B.MODEL.exists(),reason="local timing candidate not built")
def test_exported_branch_advances_only_and_matches_the_active_interval():
    rng = np.random.default_rng(258)
    p = rng.uniform(0,1,(1000,4)).astype("f")
    x = rng.normal(size=(1000,4,448)).astype("f")
    p[0]=[0.,0.,0.,0.]
    p[1]=[1.,0.,0.,0.]
    d = V.Calls(x,p,None,None,None,None,None)
    at,changed,ms = Check.replay(Check.branch(),x,p)
    assert at[0]==1504 and at[1]==224
    assert (at<=V.current(d)).all() and (at>=224).all()
    assert (ms>=0).all() and (ms<=224).all() and np.any(changed)
    assert not np.any(changed.sum(axis=1)>1)

