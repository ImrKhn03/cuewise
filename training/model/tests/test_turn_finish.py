"""Regression checks for comparing policies after removal of the continuation hold."""
from dataclasses import replace
import numpy as np
from model import turn_finish as F
from turn_hold import at_reads
from turn_packets import CONTROL
from turn_first import deadlines, RULES
from turn_finish_vad import decisions, collect, comparators, matched_timer, paired_changes, NAMES, R
from turn_cut_audit import profile

DEFAULT = replace(CONTROL, max_hold_ms=0, end_of_turn_threshold=.81, silence_slope=3.)


def test_finish_clock_and_no_change_rule_match_sdk_at_all_reads():
    rng = np.random.default_rng(459)
    scores = rng.uniform(size=(1000, 4, 2))
    scores[:400,2:] = np.nan
    scores[400:600,1:] = np.nan
    times = at_reads(scores, DEFAULT)
    p = scores[:,:,0]
    correction = rng.normal(size=p.shape)
    np.testing.assert_array_equal(F.deadlines(p, correction, [F.BASE])[:,0], times)
    variants = deadlines(F.Replay(None, None, p, None), correction)
    np.testing.assert_array_equal(variants[:,0], times)
    for j in range(len(RULES)):
        np.testing.assert_array_equal(variants[times>500,j], times[times>500])
        assert np.all((200 <= variants[times<=500,j]) & (variants[times<=500,j] <= 500))


def test_zero_residual_returns_zero_projection_and_fit_tracks_direction():
    rng = np.random.default_rng(30)
    x = rng.normal(size=(300,5))
    p = np.full(len(x), .5)
    np.testing.assert_array_equal(F.solve(x,p,p), np.zeros(6))
    w = F.solve(x,p,x[:,0] > 0)
    assert w[0] > 0 and np.isfinite(w).all()


def test_only_the_historical_decision_depends_on_continuation():
    events = np.array([[0,1600]])
    scores = np.zeros((1, len(R.TICKS), 5))
    scores[:,:,0] = .95
    low = decisions(events, scores, DEFAULT, np.zeros(4))[0][1]
    scores[:,:,1] = .95
    high = decisions(events, scores, DEFAULT, np.zeros(4))[0][1]
    assert low == [224]*len(NAMES)
    assert high == [1504]+[224]*(len(NAMES)-1)


def test_earlier_second_read_only_sees_audio_before_resumption():
    events = np.array([[0,512]])
    scores = np.full((1,len(R.TICKS),5), np.nan)
    scores[0,0] = [.01, .8, 0, 0, 0]
    scores[0,R.TICKS.index(480)] = [.99, .8, 0, 0, 0]
    result = decisions(events, scores, DEFAULT, np.zeros(4))[0][1]
    assert result[NAMES.index("read_480")] == 480
    assert result[NAMES.index("current")] is None


def test_missed_and_unmatched_endings_are_always_in_the_latency_denominator():
    rows = [dict(decision_time=i, end_of_turn=True, pause_s=.5) for i in (1,2,3)]
    waits = {k:[] for k in NAMES}
    collect(rows, [(1000,[1400]*len(NAMES)), (2000,[2500]*len(NAMES))], waits)
    for values in waits.values():
        assert values[0] == 400 and np.isnan(values[1:]).all()


def test_timer_charges_a_miss_and_smart_turn_never_uses_future_audio():
    rows = [dict(decision_time=1., end_of_turn=True, pause_s=.480),
            dict(decision_time=2., end_of_turn=True, pause_s=None)]
    events = np.array([[1000,1480], [2000,4000]])
    fired = [(1000, [None]*len(NAMES)), (2000, [2480]*len(NAMES))]
    timer = matched_timer([(rows, events, fired, [.5, .501])])
    assert timer == 480
    comparators(events, fired, [.5, .501], timer)
    assert fired[0][1][-3:] == [None,None,None]
    assert fired[1][1][-3:] == [2224,2800,2480]


def test_paired_changes_keep_each_conversation_together():
    result = paired_changes({"current":[np.nan,800,800], "edit":[200,900,900]}, ["a","b","b"])
    assert result["edit"]["conversations"] == 2
    assert result["edit"]["by_call_ms"] == [-1304,100]
    assert result["current"]["mean_change_ms_95"] == [0,0]


def test_audit_counts_only_new_cuts_before_resumption(monkeypatch):
    monkeypatch.setattr("turn_cut_audit.E.group", lambda row: "clean")
    d = F.Replay(np.array([.75,.75,.75,.75]), np.array([False,False,False,True]),
                 None, np.array(["a","a","a","a"]))
    stats = profile([{}]*4, d, np.array([750,600,900,900]), np.array([550,500,750,500]))
    assert stats["extra"] == 1 and stats["earlier_ends"] == 1
    assert stats["within_ms"]["100"] == 0 and stats["within_ms"]["200"] == 1
