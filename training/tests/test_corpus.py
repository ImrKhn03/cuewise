"""Tests for timing repair and speaker-disjoint splits in ``corpus.py``."""
import pytest

import corpus as C


def tok(i, start, end, kind="word", text="w"):
    return C.Token(id=f"w{i}", kind=kind, start=start, end=end, text=text)


def test_half_timed_words_borrow_neighbour_edges():
    words, unc, _ = C.resolve_times([tok(0, 1.0, 1.4), tok(1, None, 1.6, text="'s"), tok(2, 2.0, None), tok(3, 2.3, 2.5)])
    assert [(w.start, w.end) for w in words] == [(1.0, 1.4), (1.4, 1.6), (2.0, 2.3), (2.3, 2.5)]
    assert unc == []


def test_untimed_words_become_uncertain_between_neighbours():
    words, unc, _ = C.resolve_times([tok(0, 1.0, 1.4), tok(1, None, None), tok(2, 3.0, 3.2)])
    assert len(words) == 2 and unc == [(1.4, 3.0)]


def test_untimed_words_are_bounded_by_their_segment():
    toks = [tok(0, 1.0, 1.4), tok(1, None, None), tok(2, 60.0, 60.2)]
    _, unc, _ = C.resolve_times(toks, segment_of={"w1": (10.0, 12.0)})
    assert unc == [(10.0, 12.0)]


def test_unbounded_untimed_words_make_the_track_unknown():
    _, unc, _ = C.resolve_times([tok(0, None, None)])
    assert unc == [(0.0, float("inf"))]


def test_gaps_are_uncertain_and_vocal_sounds_are_separate():
    toks = [tok(0, 1.0, 2.0, kind="gap"), tok(1, 3.0, 4.0, kind="vocal"), tok(2, 5.0, 5.0, kind="gap")]
    words, unc, vocal = C.resolve_times(toks)
    assert words == [] and unc == [(1.0, 2.0)] and vocal == [(3.0, 4.0)]


def test_merge_intervals():
    assert C.merge_intervals([(3, 4), (1, 2), (1.5, 2.5), (5, 5)]) == [(1, 2.5), (3, 4)]


# --- splits --------------------------------------------------------------------------


def fs(*xs):
    return frozenset(xs)


def test_disjoint_groups_are_dealt_without_drops():
    spk = {f"m{i}": fs(f"g{i // 2}a", f"g{i // 2}b") for i in range(20)}  # 10 groups of 2 meetings
    out = C.assign_splits(spk, {s: 1.0 for s in spk})
    assert "dropped" not in out.values()
    assert {v for v in out.values()} == {"train", "val", "test"}
    C.check_speaker_disjoint(out, spk)


def test_giant_component_is_split_without_speaker_leaks():
    spk = {f"core{i}": fs("boss", f"p{i}", f"p{i + 1}") for i in range(12)}
    spk |= {f"edu{i}": fs("t1", "t2", "t3") for i in range(3)}
    spk["bridge"] = fs("boss", "t1")
    out = C.assign_splits(spk, {s: 1.0 for s in spk})
    C.check_speaker_disjoint(out, spk)
    assert out["edu0"] == "test" and out["bridge"] == "dropped"
    assert sum(v == "train" for v in out.values()) == 12


def test_preset_partition_drops_leaking_train_sessions():
    spk = {"a": fs("x"), "b": fs("x", "y"), "c": fs("z"), "d": fs("w")}
    out = C.assign_splits(spk, {s: 1.0 for s in spk}, preset={"a": "test", "c": "val"})
    assert out == {"a": "test", "b": "dropped", "c": "val", "d": "train"}


def test_preset_with_shared_val_test_speaker_raises():
    spk = {"a": fs("x"), "b": fs("x")}
    with pytest.raises(ValueError):
        C.assign_splits(spk, {"a": 1.0, "b": 1.0}, preset={"a": "test", "b": "val"})


def test_check_speaker_disjoint_detects_leak():
    with pytest.raises(ValueError):
        C.check_speaker_disjoint({"a": "train", "b": "test"}, {"a": fs("x"), "b": fs("x")})
