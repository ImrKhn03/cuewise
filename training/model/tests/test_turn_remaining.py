"""Only a pending reply may change at the 500, 800 or 1200 ms reads."""
import numpy as np
from model.turn_remaining import deadlines, labels, solve, project, respects
from model.repeated import timers


def test_neutral_projection_matches_incumbent_including_missing_windows():
    rng = np.random.default_rng(4)
    p = rng.uniform(0., 1., size=(4000, 4, 2))
    p[:1500, 2:] = np.nan
    p[1500:2000, 3:] = np.nan
    expected = timers(p[:,:,0], p[:,:,1], np.array([.81]), 3)
    np.testing.assert_array_equal(deadlines(p, np.zeros_like(p), [(1., .2, .25)]), expected)


def test_earlier_decision_is_final_and_a_new_read_can_clear_a_hold():
    p = np.tile([.03,.9], (4,4,1))
    p[0,0] = [.97,.1]
    p[1,1] = [.9,.1]
    p[3,1:] = np.nan
    estimates = np.zeros_like(p)
    estimates[0:2, 1, 1] = 1.
    estimates[1, 2, 0] = 1.
    estimates[2:, 1, 0] = 1.
    np.testing.assert_array_equal(deadlines(p, estimates, [(1., .2, .25)])[:,0], [200,800,500,1500])


def test_label_never_counts_finished_turns_as_cut_ins():
    y = labels(np.array([1,0,0,0],bool), np.array([.79,.8,.801,1.5]), np.array([1,1,1,3]))
    np.testing.assert_array_equal(y, [[1,0],[0,1],[0,0],[0,1]])


def test_fit_is_finite_and_transferable_to_new_rows():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(200,12))
    w = solve(x, np.stack([x[:,0] > 0, x[:,4] < 0],axis=1))
    result = project(w, rng.normal(size=(50,12)))
    assert result.shape == (50,2)
    assert np.all((result >= 0) & (result <= 1))


def test_speedup_never_overrides_a_protected_regression():
    base = dict(cuts=100, mean_ms=570, p90_ms=1200, missed=10, ceiling=8, by_500=300)
    assert respects(base, base)
    for k in base:
        candidate = dict(base, mean_ms=500)
        candidate[k] = base[k] + (-1 if k == "by_500" else 1)
        assert not respects(base, candidate)

