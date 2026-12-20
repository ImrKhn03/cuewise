"""Boundary cases for the continuation ablation."""
from dataclasses import replace

import numpy as np
from cuewise.policy import Policy
from model.repeated import Replay, timers
from turn_hold import at_reads, matched_timer, metrics

BASE = Policy(end_of_turn_threshold=.81, silence_slope=3, reply_timeout_ms=1500, max_hold_ms=1500)


def test_hold_and_ceiling_are_independent():
    values = np.tile([.2, .9], (1, 4, 1))
    assert at_reads(values, BASE)[0] == 1500
    assert 800 < at_reads(values, replace(BASE, max_hold_ms=0))[0] < 1500
    assert at_reads(values, replace(BASE, reply_timeout_ms=800))[0] == 800


def test_stale_scores_do_not_overrule_an_earlier_decision():
    values = np.tile([.03, .9], (1, 4, 1))
    values[0, 0] = .97, .1
    assert at_reads(values, BASE)[0] == 200


def test_production_deadlines_equal_the_parent_replay():
    p = np.random.default_rng(42).uniform(0., 1., size=(400, 4, 2))
    times = timers(p[:, :, 0], p[:, :, 1], np.array([BASE.threshold]), BASE.silence_slope)
    np.testing.assert_array_equal(at_reads(p, BASE), times[:, 0])


def test_a_missed_ending_is_never_counted_as_a_reply_at_the_ceiling():
    calls = Replay(np.array([1.5, 2., 1.]), np.array([True, True, False]),
                   np.zeros((3, 4, 2)), np.array(["a", "b", "c"]))
    result = metrics(calls, {"parent":np.full(3, 1500)})["parent"]
    assert result["ceiling_1500"] == result["missed"] == 1
    assert result["cuts"] == 0


def test_a_matched_timer_charges_the_missed_ending_penalty():
    calls = Replay(np.array([.25, 2., 1.]), np.array([True, True, False]),
                   np.zeros((3, 4, 2)), np.array(["a", "b", "c"]))
    assert matched_timer(calls, 1000.) == 500


def test_long_wait_savings_are_separate_from_recovered_misses():
    calls = Replay(np.array([1.5, 2., 1.]), np.array([True, True, False]),
                   np.zeros((3, 4, 2)), np.array(["a","b","c"]))
    got = metrics(calls, {"parent":np.full(3,1500), "short":np.array([500,1100,700])})["short"]
    assert got["previous_timeouts_earlier"] == 1
    assert got["previous_timeouts_saved_ms"] == 400
    assert got["recovered_misses"] == 1
    assert got["mid_before_parent"] == 1

