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


def test_grid_matches_runtime_at_every_read_and_deadline():
    from cuewise.cue import decide, reply_after_ms
    from cuewise.policy import Policy
    from model.replay import outcome
    rng = np.random.default_rng(0)
    n = 200
    pause = rng.uniform(0.1, 3.0, n)
    ends = rng.random(n) < 0.4
    reads = {d: np.where(pause > d, rng.random(n), np.nan) for d in L.ENGINE_READS}
    cont = {d: rng.random(n) for d in reads}
    temperature = 1.7411
    g = L.grid(pause, ends, reads, cont, temperature)
    for level, slope in [(0., 0.), (1.1, .5), (-2., 4.), (5., 9.)]:
        policy = Policy(end_of_turn_threshold=round(float(1 / (1 + np.exp(-level / temperature))), 4),
                        silence_slope=round(slope / temperature, 4), reply_timeout_ms=1500)
        expected = []
        for i in range(n):
            at = 1500
            for d in reads:
                if at <= d * 1000 or d >= pause[i]:
                    break
                p = reads[d][i]
                scores = {"end_of_turn": 1 / (1 + ((1 - p) / p) ** (1 / temperature)), "will_continue": cont[d][i]}
                at = d * 1000 if decide(scores, policy, False, d * 1000) == "end_turn" else reply_after_ms(scores, policy)
            expected.append(at / 1000 if pause[i] > at / 1000 else np.nan)
        got = L.deadlines(pause, reads, cont, [level], slope, temperature)[:, 0]
        np.testing.assert_allclose(got, expected, equal_nan=True)
        assert g[level, slope] == outcome(np.array(expected), ends, 1.5)
