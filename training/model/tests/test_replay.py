import numpy as np

from model.replay import agents, curve, delay_at, fixed_wait, model_replies, outcome, pick_slopes, rule_curve, rule_replies, table

NAN, INF = np.nan, np.inf


def test_a_fixed_wait_replies_only_in_pauses_longer_than_the_wait():
    at = fixed_wait(np.array([0.3, 0.9, INF]), 0.5)
    assert np.isnan(at[0]) and at[1] == 0.5 and at[2] == 0.5


def test_a_model_replies_at_its_first_confident_read_and_at_the_ceiling_otherwise():
    pause_s = np.array([0.3, 0.9, 2.0, INF, 1.0])
    reads = {0.2: np.array([0.9, 0.1, 0.1, 0.1, 0.4]), 0.5: np.array([NAN, 0.8, 0.2, 0.3, 0.4]), 0.8: np.array([NAN, 0.9, 0.2, 0.3, 0.4])}
    at = model_replies(pause_s, reads, threshold=0.5, ceiling=1.5)
    assert at[0] == 0.2 and at[1] == 0.5        # confident at once; confident at the second read
    assert at[2] == 1.5 and at[3] == 1.5        # never confident: the ceiling ends a long silence
    assert np.isnan(at[4])                      # never confident and the caller resumed before the ceiling


def test_outcome_counts_cut_offs_inside_turns_and_delay_at_turn_ends():
    end_of_turn = np.array([True, True, False, False])
    result = outcome(np.array([0.2, NAN, 0.5, NAN]), end_of_turn, ceiling=1.5)
    assert result["false_cutoff_rate"] == 0.5                     # one of the two pauses inside a turn was cut into
    assert abs(result["mean_delay_s"] - (0.2 + 1.5) / 2) < 1e-9   # a turn end the agent never replied to counts as the ceiling


def test_the_curve_keeps_only_points_nothing_beats_and_gives_the_delay_at_a_rate():
    points = [{"false_cutoff_rate": 0.1, "mean_delay_s": 0.9}, {"false_cutoff_rate": 0.1, "mean_delay_s": 0.7},
              {"false_cutoff_rate": 0.2, "mean_delay_s": 0.8}, {"false_cutoff_rate": 0.3, "mean_delay_s": 0.4}]
    kept = curve(points)
    assert [(p["false_cutoff_rate"], p["mean_delay_s"]) for p in kept] == [(0.1, 0.7), (0.3, 0.4)]
    assert delay_at(kept, 0.2) == 0.7 and delay_at(kept, 0.3) == 0.4 and delay_at(kept, 0.05) is None


def test_a_model_that_knows_the_turn_ends_replies_sooner_than_any_fixed_wait_at_the_same_cut_off_rate():
    rng = np.random.default_rng(0)
    end_of_turn = rng.random(400) < 0.4
    pause_s = np.where(end_of_turn, rng.uniform(1.0, 3.0, 400), rng.uniform(0.25, 1.4, 400))
    knows = np.where(end_of_turn, 0.9, 0.1)
    reads = {d: np.where(pause_s > d + 0.03, knows, NAN) for d in (0.2, 0.5, 0.8)}
    delays = table(agents(pause_s, end_of_turn, {"oracle": reads}, ceiling=1.5))
    assert abs(delays["oracle"]["5%"] - 0.2) < 1e-9 and delays["fixed wait"]["5%"] > 1.0


def test_counting_the_silence_lets_an_unsure_score_reply_later_instead_of_never():
    inf = np.inf
    pause_s = np.array([inf, inf, inf, 0.6])
    reads = {0.2: np.array([0.9, 0.3, 0.3, 0.3]), 0.5: np.array([0.9, 0.3, 0.8, 0.3]), 0.8: np.array([0.9, 0.3, 0.8, np.nan])}
    logit = lambda p: float(np.log(p / (1 - p)))
    # b = 0: the score alone, as model_replies does it (the unsure pause waits for the ceiling)
    assert np.allclose(rule_replies(pause_s, reads, logit(0.7), 0.0), model_replies(pause_s, reads, 0.7), equal_nan=True)
    # b = 2: 0.3 against 0.7 is 1.69 log-odds short, made up by 0.85 s of silence; a better read in between replies sooner
    assert np.allclose(rule_replies(pause_s, reads, logit(0.7), 2.0), [0.2, 0.85, 0.5, np.nan], equal_nan=True)
    # a very steep slope is a fixed wait: every pause still silent is answered at the same moment
    assert np.allclose(rule_replies(pause_s, reads, 425.0, 1000.0), [0.45, 0.45, 0.45, 0.45])


def test_the_slope_for_a_set_is_chosen_on_the_other_sets():
    point = lambda delay: [{"false_cutoff_rate": 0.05, "mean_delay_s": delay}]
    curves = {"a": {0.0: point(1.0), 4.0: point(0.5)}, "b": {0.0: point(1.0), 4.0: point(0.6)}, "c": {0.0: point(0.4), 4.0: point(2.0)}}
    per_set, overall = pick_slopes(curves)
    assert per_set == {"a": 0.0, "b": 0.0, "c": 4.0} and overall == 0.0   # c's own best (0) plays no part in c's slope


def test_a_model_whose_score_is_poor_still_matches_a_fixed_wait_once_the_silence_counts():
    rng = np.random.default_rng(1)
    ends = rng.random(600) < 0.5
    pause_s = np.where(ends, np.inf, rng.uniform(0.25, 1.5, 600))  # pauses inside a turn are short: silence tells
    reads = {d: np.where(pause_s > d, rng.uniform(0.3, 0.7, 600), np.nan) for d in (0.2, 0.5, 0.8, 1.2, 1.6, 2.0)}  # noise
    wait = curve([{**outcome(fixed_wait(pause_s, w), ends)} for w in np.arange(0.2, 3.01, 0.05)])
    assert delay_at(rule_curve(pause_s, ends, reads, 0.0), 0.05) > delay_at(wait, 0.05) + 0.5
    assert delay_at(rule_curve(pause_s, ends, reads, 14.0), 0.05) < delay_at(wait, 0.05) + 0.15
