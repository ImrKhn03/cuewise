"""Acoustic and statistical checks for the Phase 1 first-read experiments."""
import numpy as np
import pytest

from model import turn_prosody as acoustic, turn_compare, turn_donor
from cuewise import runtime


def test_terminal_run_behaves_on_silence_and_multiple_runs():
    assert acoustic.speech_run(np.zeros(10, dtype=bool)) == 0
    assert acoustic.speech_run(np.ones(10, dtype=bool)) == 10
    assert acoustic.speech_run(np.array([1, 1, 0, 1, 1, 1, 0], bool)) == 3


def test_acoustic_screen_reads_only_a_fixed_past():
    mel = runtime.features(np.zeros(0, np.float32))[0]
    x = acoustic.prosody(mel)
    assert x.shape == (110,) and np.isfinite(x).all()
    np.testing.assert_array_equal(x[-12:], 0)
    with pytest.raises(ValueError):
        acoustic.prosody(mel[:, :-1])
    # A word that fades before the pause has negative energy slope.
    mel[:, -50:-20] = np.linspace(1., 0., 30)
    assert acoustic.prosody(mel)[0] < 0


def test_folded_score_applies_to_unseen_rows():
    rng = np.random.default_rng(9)
    train = rng.normal(size=(200, 5))
    valid = rng.normal(size=(100, 5))
    scores, _, weight = turn_compare.fit(train, (train[:, 0] > 0).astype(float),
        np.repeat(list("abcdefghij"), 20), {"set":valid})
    np.testing.assert_allclose(np.c_[valid, np.ones(100)] @ weight, scores["set"], atol=1e-10)


def test_pooled_gain_cannot_hide_a_set_regression():
    y = {"a":np.array([0,1]), "b":np.array([0]*10+[1]*10)}
    before = {"a":np.array([0,1]), "b":np.arange(20)[::-1]}
    out = turn_compare.results({n:-x for n,x in before.items()}, y, before)
    assert out["auroc"]["pooled"]["gain"] > .02
    assert not out["passed"]


@pytest.mark.skipif(not turn_donor.FILES["mini"].exists(), reason="local donor unavailable")
def test_hidden_states_never_carry_across_callers():
    net = turn_donor.Mini()
    audio = np.random.default_rng(8).normal(0, .1, 16000).astype(np.float32)
    reference = net.run([audio])
    assert reference.shape == (1, 768) and np.isfinite(reference).all()
    net.run([-audio])
    np.testing.assert_array_equal(reference, net.run([audio]))

