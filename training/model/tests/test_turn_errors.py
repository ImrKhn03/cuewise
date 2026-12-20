"""Tests for eval/turn_errors.py: the timing patterns that make a who-spoke-next label ambiguous."""
import numpy as np
import pytest
import soundfile as sf

import turn_errors as T

RATE = 16000


def track(path, spans, seconds=8.0):
    rng = np.random.default_rng(len(spans))
    audio = rng.normal(0, 1e-4, int(seconds * RATE)).astype(np.float32)
    for start, stop in spans:
        audio[int(start * RATE):int(stop * RATE)] = rng.normal(0, 0.3, int((stop - start) * RATE))
    sf.write(path, audio, RATE)


@pytest.fixture
def call(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "ROOT", tmp_path)

    def make(own, other, **row):
        name = f"c{len(list(tmp_path.iterdir()))}"
        track(tmp_path / f"{name}.ch0.flac", own)
        track(tmp_path / f"{name}.ch1.flac", other)
        return T.group({"audio_path": f"{name}.ch0.flac", "decision_time": 2.0, **row})
    return make


def test_talk_over_the_last_half_second_is_crosstalk(call):
    assert call([(0, 2)], [(1.7, 2.5)], end_of_turn=True, floor_after_s=0.0, pause_s=3.0) == "crosstalk"


def test_a_short_reply_the_caller_talks_straight_after_is_an_acknowledgment(call):
    assert call([(0, 2), (3.0, 5)], [(2.3, 2.7)], end_of_turn=True, floor_after_s=0.3, pause_s=1.0) \
        == "acknowledgment_taken_as_floor"


def test_a_real_reply_is_a_clean_hand_over(call):
    assert call([(0, 2), (6.0, 7)], [(2.3, 5.0)], end_of_turn=True, floor_after_s=0.3, pause_s=4.0) == "clean"


def test_a_long_silence_nobody_fills_is_nobody_answered(call):
    assert call([(0, 2), (3.4, 5)], [], end_of_turn=False, pause_s=1.4) == "nobody_answered"


def test_partner_sound_inside_a_held_pause_is_a_murmur(call):
    assert call([(0, 2), (2.8, 5)], [(2.3, 2.5)], end_of_turn=False, pause_s=0.8) == "partner_murmur"


def test_a_short_quiet_hold_is_clean(call):
    assert call([(0, 2), (2.5, 5)], [], end_of_turn=False, pause_s=0.5) == "clean"
