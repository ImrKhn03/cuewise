"""Tests for model.live_rule: the engine's Smart Turn rule and the matched choice of a reply rule."""
import numpy as np

from model import live_rule as L


def test_smart_turn_engine_reads_once_then_waits_for_the_ceiling():
    pause = np.array([0.3, 0.3, 2.0, 0.1])
    first = np.array([0.9, 0.2, 0.2, np.nan])
    at = L.smart_turn_engine(pause, first)
    assert at[0] == 0.2 and np.isnan(at[1]) and at[2] == L.CEILING_S and np.isnan(at[3])


def test_choose_keeps_cut_offs_at_or_below_the_limit_on_every_set():
    grids = {"a": {(0.0, 0.0): {"false_cutoff_rate": 0.30, "mean_delay_s": 0.3}, (1.0, 0.0): {"false_cutoff_rate": 0.10, "mean_delay_s": 0.8}},
             "b": {(0.0, 0.0): {"false_cutoff_rate": 0.05, "mean_delay_s": 0.3}, (1.0, 0.0): {"false_cutoff_rate": 0.05, "mean_delay_s": 0.9}}}
    assert L.choose(grids, {"a": 0.2, "b": 0.2}, ["a", "b"]) == (1.0, 0.0)
    assert L.choose(grids, {"a": 0.2, "b": 0.2}, ["b"]) == (0.0, 0.0)
    assert L.choose(grids, {"a": 0.01, "b": 0.2}, ["a", "b"]) is None


def test_fast_grid_matches_rule_replies():
    from model.replay import outcome, rule_replies
    rng = np.random.default_rng(0)
    n = 300
    pause_s = rng.uniform(0.1, 3.0, n)
    eot = rng.random(n) < 0.4
    reads = {d: np.where(pause_s > d, rng.random(n), np.nan) for d in L.ENGINE_READS}
    g = L.grid(pause_s, eot, reads)
    for key in [(0.0, 0.0), (1.1, 0.5), (-2.0, 4.0), (5.0, 9.0)]:
        want = outcome(rule_replies(pause_s, reads, key[0], key[1], L.CEILING_S), eot, L.CEILING_S)
        assert g[key] == want
