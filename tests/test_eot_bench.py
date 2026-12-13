"""The scoring in eval/eot_bench.py, on silences small enough to work out by hand."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("eot_bench", Path(__file__).parent.parent / "eval" / "eot_bench.py")
eot_bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = eot_bench
spec.loader.exec_module(eot_bench)

# Two turn ends scored 0.9 and 0.3. Two mid-turn pauses: 0.5 s scored 0.8, and 2 s scored 0.1.
SCORE = np.array([0.9, 0.3, 0.8, 0.1])
DURATION = np.array([3.0, 3.0, 0.5, 2.0])
TURN_END = np.array([True, True, False, False])


def test_the_four_numbers_follow_the_benchmarks_rules():
    numbers = eot_bench.standing(SCORE, DURATION, TURN_END)
    # Waiting 300 ms on average needs both turn ends to fire (threshold under 0.3): the 0.5 s pause fires too and is cut.
    assert numbers["cutoffs_at_300ms"] == pytest.approx(0.5)
    # With 600 ms the host can act at 0.5 s, by when that pause is over; the 2 s pause never fires and no timeout cuts it.
    assert numbers["cutoffs_at_600ms"] == pytest.approx(0.0)
    # Cutting nothing: act at 0.5 s with both turn ends fired (0.5 s), which beats firing on the 0.9 alone (0.2 s and a timeout).
    assert numbers["wait_at_5pct_s"] == pytest.approx(0.5) and numbers["wait_at_10pct_s"] == pytest.approx(0.5)


def test_pauses_shorter_than_the_score_point_or_longer_than_five_seconds_do_not_count():
    score = np.append(SCORE, [0.99, 0.99])
    duration = np.append(DURATION, [0.1, 6.0])
    turn_end = np.append(TURN_END, [False, False])
    assert eot_bench.counted(duration, turn_end).tolist() == [False, False, True, True, False, False]
    assert eot_bench.standing(score, duration, turn_end) == eot_bench.standing(SCORE, DURATION, TURN_END)


def test_a_pause_that_outlasts_every_timeout_is_always_cut_and_a_budget_nobody_meets_has_no_number():
    numbers = eot_bench.standing(np.array([0.9, 0.0]), np.array([3.0, 4.0]), np.array([True, False]))
    assert numbers["cutoffs_at_300ms"] == pytest.approx(1.0)           # 4 s is longer than the longest timeout, 3.5 s
    assert numbers["wait_at_5pct_s"] is None and numbers["wait_at_10pct_s"] is None


def test_a_silence_counted_twice_is_a_silence_seen_twice():
    doubled = eot_bench.standing(SCORE, DURATION, TURN_END, weight=np.array([1.0, 1.0, 2.0, 1.0]))
    twice = eot_bench.standing(np.append(SCORE, 0.8), np.append(DURATION, 0.5), np.append(TURN_END, False))
    assert doubled == pytest.approx(twice)


def test_differences_come_with_an_interval_from_resampled_conversations():
    rng = np.random.default_rng(0)
    turn_end = rng.random(400) < 0.5
    duration = np.where(turn_end, 3.0, rng.uniform(0.2, 2.0, 400))
    good = np.where(turn_end, 0.8, 0.2) + rng.normal(0, 0.05, 400)
    poor = rng.random(400)
    sessions = [f"s{i // 4}" for i in range(400)]
    gaps = eot_bench.differences({"good": good, "poor": poor}, "poor", duration, turn_end, sessions, draws=40)
    low, high = gaps["good"]["cutoffs_at_300ms"]
    assert set(gaps) == {"good"} and low <= high < 0                    # the model that tells them apart cuts in less
