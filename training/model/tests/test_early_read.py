"""Tests for model.early_read: only the first stop of a playback period counts, scored like the device replay."""
import numpy as np
import pytest

from model import early_read as E


def test_first_stop_is_the_earliest_stopping_read_of_each_case():
    case = np.array([0, 0, 0, 1, 1, 3])
    stop = np.array([[False, True], [True, True], [True, False], [False, False], [False, True], [True, True]])
    first = E.first_stops(case, stop, 4)
    assert first.tolist() == [[1, 0], [-1, 4], [-1, -1], [5, 5]]


def test_reads_out_of_order_are_refused():
    with pytest.raises(ValueError):
        E.first_stops(np.array([1, 0]), np.array([True, True]), 2)


def test_outcomes_follow_the_device_replay_rules():
    target = ["take", "take", "ack", "take", "ack", "take"]
    case = np.array([0, 1, 2, 3, 3, 4, 5])
    at = np.array([400., 1200., 500., 300., 700., 600., -40.])
    onset = np.array([0., 0., 0., 500., 100., 0., -100.])
    stop = np.array([True, True, True, False, False, False, True])
    counts, median = E.outcomes(np.array(target), case, at, onset, E.first_stops(case, stop, 6))
    # case 0 timely; case 1 stops too late; case 2 stops on an acknowledgment;
    # case 3 is missed but had an aligned read; case 4 stays quiet; case 5 stops before the labelled onset.
    assert {k: int(v[0]) for k, v in counts.items()} == dict(
        timely=1, false=1, mistimed=2, aligned_miss=1, other_miss=0, quiet=1, pre=1)
    assert median[0] == 400.


def test_median_is_missing_without_a_timely_stop():
    counts, median = E.outcomes(np.array(["ack"]), np.array([0]), np.array([300.]), np.array([0.]),
                                np.array([[0]]))
    assert int(counts["false"][0]) == 1 and np.isnan(median[0])
