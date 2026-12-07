"""Unit tests for the pause and overlap label rules in ``labels.py``."""
import random

import pytest

import labels as L
from labels import Word


def spurts(spec):
    """spec: {speaker: [(start, end, "text"), ...]} -> spurts per speaker (one word per tuple)."""
    return {
        spk: L.build_spurts(spk, [Word(s, e, t) for s, e, t in words]) for spk, words in spec.items()
    }


def pauses(spec, session_end=100.0, **kw):
    events, _ = L.label_pauses(spurts(spec), session_end, **kw)
    return events


def one_pause(spec, speaker="S", **kw):
    evs = [e for e in pauses(spec, **kw) if e.speaker == speaker]
    return evs[0]


# --- backchannel lexicon -------------------------------------------------------------


@pytest.mark.parametrize(
    "words, expected",
    [
        (["Mm-hmm", "."], True),
        (["Yeah", ",", "yeah"], True),
        (["I", "see"], True),
        (["Oh", "okay"], True),
        (["O_K"], True),
        (["uh"], False),
        (["No"], False),
        (["Yeah", "I", "think", "so"], False),
        ([], False),
    ],
)
def test_backchannel_text(words, expected):
    assert L.is_backchannel_text(words) is expected


def test_bc_like_requires_short_spurt():
    short = L.Spurt("B", 0.0, 0.4, ("yeah",))
    long = L.Spurt("B", 0.0, 1.5, ("yeah", "yeah"))
    assert short.bc_like and not long.bc_like


# --- talkspurts ----------------------------------------------------------------------


def test_build_spurts_merges_short_gaps_and_splits_long_ones():
    words = [Word(0.0, 0.5, "a"), Word(0.55, 1.0, "b"), Word(1.1, 1.5, "c")]
    sp = L.build_spurts("S", words)
    assert [(s.start, s.end, s.words) for s in sp] == [(0.0, 1.0, ("a", "b")), (1.1, 1.5, ("c",))]


def test_build_spurts_rejects_negative_duration():
    with pytest.raises(ValueError):
        L.build_spurts("S", [Word(1.0, 0.5, "x")])


# --- pauses --------------------------------------------------------------------------


def test_short_pause_then_resume_is_hold():
    e = one_pause({"S": [(0, 2, "so"), (2.5, 4, "then")]})
    assert e.pause_s == pytest.approx(0.5)
    assert e.will_continue and not e.end_of_turn


def test_long_pause_then_resume_without_floor_change():
    e = one_pause({"S": [(0, 2, "so"), (4, 5, "then")]})
    assert not e.will_continue and not e.end_of_turn


def test_other_speaker_takes_floor_is_end_of_turn():
    e = one_pause({"S": [(0, 2, "question"), (8, 9, "ok")], "B": [(2.4, 5, "answer")]})
    assert e.end_of_turn and not e.will_continue
    assert e.floor_taker == "B"
    assert e.floor_time == pytest.approx(2.9)


def test_backchannel_in_pause_does_not_take_floor():
    e = one_pause({"S": [(0, 2, "so"), (2.6, 4, "then")], "B": [(2.1, 2.4, "mm-hmm")]})
    assert not e.end_of_turn and e.will_continue


def test_short_non_backchannel_attempt_does_not_take_floor():
    e = one_pause({"S": [(0, 2, "so"), (2.6, 4, "then")], "B": [(2.2, 2.4, "so")]})
    assert not e.end_of_turn


def test_overlapping_takeover_counts_only_speech_after_pause_onset():
    e = one_pause({"S": [(0, 2, "done"), (10, 11, "ok")], "B": [(1.7, 4, "next")]})
    assert e.end_of_turn
    assert e.floor_time == pytest.approx(2.5)


def test_floor_change_and_quick_resume_are_independent_heads():
    e = one_pause({"S": [(0, 2, "a"), (2.9, 4, "b")], "B": [(2.1, 2.8, "but")]})
    assert e.end_of_turn and e.will_continue


def test_final_spurt_is_end_of_turn():
    evs = pauses({"S": [(0, 2, "bye")]}, session_end=10)
    assert len(evs) == 1 and evs[0].end_of_turn and not evs[0].will_continue
    assert evs[0].next_onset is None


def test_speech_running_to_session_end_has_no_pause():
    assert pauses({"S": [(0, 9.95, "x")]}, session_end=10.0) == []


def label_with_uncertainty(spec, uncertain):
    events, dropped = L.label_pauses(spurts(spec), 100, uncertain=uncertain)
    return [e for e in events if e.speaker == "S"], dropped


def test_uncertain_other_speaker_masks_end_of_turn_only():
    evs, _ = label_with_uncertainty({"S": [(0, 2, "a"), (3, 4, "b")]}, {"B": [(2.1, 2.9)]})
    e = evs[0]
    assert e.t0 == 2 and e.end_of_turn is None and e.will_continue is True


def test_short_uncertain_span_cannot_flip_label():
    evs, _ = label_with_uncertainty({"S": [(0, 2, "a"), (2.5, 4, "b")]}, {"B": [(2.1, 2.3)]})
    assert evs[0].end_of_turn is False and evs[0].will_continue is True


def test_own_uncertain_span_masks_will_continue_only():
    evs, _ = label_with_uncertainty({"S": [(0, 2, "a"), (5, 6, "b")]}, {"S": [(2.5, 2.8)]})
    e = evs[0]
    assert e.will_continue is None and e.end_of_turn is False


def test_uncertainty_at_pause_onset_drops_pause():
    evs, dropped = label_with_uncertainty({"S": [(0, 2, "a"), (5, 6, "b")]}, {"S": [(2.0, 2.05)]})
    assert all(e.t0 != 2 for e in evs) and dropped["uncertain"] == 1


def test_pause_dropped_when_both_labels_are_masked():
    evs, dropped = label_with_uncertainty(
        {"S": [(0, 2, "a"), (5, 6, "b")]}, {"S": [(2.5, 2.8)], "B": [(2.2, 4.0)]}
    )
    assert all(e.t0 != 2 for e in evs) and dropped["uncertain"] == 1


def test_uncertainty_after_the_decision_is_ignored():
    spec = {"S": [(0, 2, "a"), (2.5, 4, "b")], "B": [(10, 12, "x")]}
    events, _ = L.label_pauses(spurts(spec), 100, uncertain={"B": [(50, 51)]})
    e = next(e for e in events if e.t0 == 2)
    assert e.end_of_turn is False and e.will_continue is True


def test_own_vocal_sound_at_pause_onset_drops_pause():
    spec = {"S": [(0, 2, "funny"), (5, 6, "yes")]}
    events, dropped = L.label_pauses(spurts(spec), 100, self_noise={"S": [(2.0, 3.0)]})
    assert all(e.t0 != 2 for e in events) and dropped["vocal_sound"] == 1


def test_flags_for_backchannel_spurt_inside_other_turn():
    e = one_pause({"S": [(3, 3.3, "yeah"), (9, 10, "so")], "B": [(0, 6, "long turn")]})
    assert e.self_bc_like and e.onset_in_overlap and e.end_of_turn


def test_pause_labels_never_see_resumption_before_decision():
    """Property: no pause event has the speaker's next word inside [t0, t0 + MIN_PAUSE_S)."""
    rng = random.Random(7)
    for _ in range(50):
        spec = {}
        for spk in "SAB":
            t, words = rng.uniform(0, 2), []
            for _ in range(30):
                d = rng.uniform(0.05, 0.6)
                words.append((t, t + d, rng.choice(["yeah", "so", "we", "mm-hmm", "go"])))
                t += d + rng.choice([0.0, 0.02, 0.15, 0.4, 1.2, 3.0])
            spec[spk] = words
        sp = spurts(spec)
        events, _ = L.label_pauses(sp, 200.0)
        for e in events:
            starts = [s.start for s in sp[e.speaker]]
            assert not any(e.t0 <= st < e.t0 + L.MIN_PAUSE_S for st in starts)
            assert e.will_continue == (e.pause_s is not None and e.pause_s <= L.WILL_CONTINUE_S)


# --- overlaps ------------------------------------------------------------------------


def overlaps(spec, **kw):
    events, _ = L.label_overlaps(spurts(spec), **kw)
    return events


def test_lexical_backchannel_during_turn():
    (e,) = overlaps({"S": [(0, 5, "long")], "B": [(2.0, 2.4, "mm-hmm")]})
    assert e.overlap_class == "backchannel" and e.lexical_bc
    assert (e.speaker, e.incumbent) == ("B", "S")
    assert e.decision_time == pytest.approx(2.0 + L.OVERLAP_DECISION_S)


def test_takeover_is_barge_in():
    (e,) = overlaps({"S": [(0, 3, "long")], "B": [(2.5, 6, "wait")]})
    assert e.overlap_class == "barge_in"


def test_long_overlap_without_floor_change_is_other():
    (e,) = overlaps({"S": [(0, 10, "long")], "B": [(3, 5, "side")]})
    assert e.overlap_class == "overlap_other"


def test_short_non_lexical_overlap_without_floor_change_is_backchannel():
    (e,) = overlaps({"S": [(0, 10, "long")], "B": [(3, 3.5, "what")]})
    assert e.overlap_class == "backchannel" and not e.lexical_bc


def test_incumbent_resuming_quickly_blocks_barge_in():
    # S stops at 3.0, B outlasts S but S resumes 0.15 s later: no floor change.
    evs = overlaps({"S": [(0, 3, "a"), (3.15, 8, "b")], "B": [(2.5, 3.6, "but no")]})
    (e,) = [x for x in evs if x.speaker == "B"]
    assert e.overlap_class == "overlap_other"
    # S's resumption lands inside B's (now long enough) spurt, so it is an overlap too.
    assert [x.speaker for x in evs] == ["B", "S"]


def test_backchannel_then_takeover_is_barge_in():
    (e,) = overlaps({"S": [(0, 3, "long")], "B": [(2.8, 3.2, "yeah"), (3.4, 6, "and then")]})
    assert e.overlap_class == "barge_in" and e.lexical_bc


def test_onset_needs_incumbent_talking_long_enough():
    assert overlaps({"S": [(0, 5, "x")], "B": [(0.3, 2, "y")]}) == []


def test_backchannel_incumbent_is_not_a_turn():
    assert overlaps({"S": [(0, 0.8, "yeah")], "B": [(0.6, 3, "so")]}) == []


def test_uncertain_overlap_is_dropped():
    events, dropped = L.label_overlaps(
        spurts({"S": [(0, 5, "x")], "B": [(2, 2.3, "yeah")]}), uncertain={"S": [(4, 6)]}
    )
    assert events == [] and dropped["uncertain"] == 1


# --- causal references ---------------------------------------------------------------


def test_context_window_ends_at_decision_and_clips_at_zero():
    assert L.context_window(5.0) == (0.0, 5.0)
    assert L.context_window(20.0) == (12.0, 20.0)


def test_context_text_excludes_unfinished_and_future_spurts():
    sp = spurts({"S": [(0, 1, "old"), (5, 6, "recent"), (9.5, 11, "ongoing"), (12, 13, "future")]})["S"]
    assert L.context_text(sp, decision_time=10.0) == "recent"
