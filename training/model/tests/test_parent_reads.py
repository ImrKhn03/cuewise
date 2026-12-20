"""Tests for model.parent_reads: which reads a pause gets and what audio each read sees."""
import numpy as np
import soundfile as sf

from model import parent_reads as P

RATE = 16000


def recording(tmp_path, seconds):
    data = np.linspace(-0.9, 0.9, int(seconds * RATE), dtype=np.float32)
    sf.write(tmp_path / "call.wav", data, RATE, subtype="FLOAT")
    return data


def test_reads_stop_once_the_caller_speaks_again(tmp_path):
    recording(tmp_path, 3.0)
    row = {"id": "t/1", "decision_time": 1.0, "pause_s": 0.6, "audio_path": "call.wav"}
    assert [ms for ms, _ in P.clips(row, tmp_path)] == [200, 500]


def test_each_read_ends_at_the_decision_time_plus_its_silence(tmp_path):
    data = recording(tmp_path, 12.0)
    row = {"id": "t/2", "decision_time": 10.0, "pause_s": None, "audio_path": "call.wav"}
    clips = dict(P.clips(row, tmp_path))
    start = 10 * RATE + 200 * 16 - 8 * RATE
    assert sorted(clips) == [200, 500, 800, 1200]
    np.testing.assert_array_equal(clips[200], data[start:10 * RATE + 200 * 16])
    np.testing.assert_array_equal(clips[1200], data[start:10 * RATE + 1200 * 16])


def test_reads_past_the_end_of_the_recording_are_padded_with_silence(tmp_path):
    data = recording(tmp_path, 1.5)
    row = {"id": "t/3", "decision_time": 1.0, "pause_s": None, "audio_path": "call.wav"}
    clip = dict(P.clips(row, tmp_path))[1200]
    assert len(clip) == RATE + 1200 * 16
    np.testing.assert_array_equal(clip[:len(data)], data)
    assert not clip[len(data):].any()
