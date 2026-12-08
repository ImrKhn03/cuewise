import numpy as np

import prepare_duplex as D


def test_segments_merge_short_gaps_and_drop_blips():
    step = D.WINDOW / D.RATE  # 32 ms
    active = np.zeros(100, bool)
    active[10:30] = True          # 0.64 s
    active[32:40] = True          # gap of 2 frames (64 ms) < 100 ms -> merged
    active[60:62] = True          # 64 ms blip < 150 ms -> dropped
    segs = D.segments(active)
    assert segs == [(round(10 * step, 3), round(40 * step, 3))]


def test_hysteresis_needs_the_on_threshold_to_start_and_the_off_threshold_to_stop():
    p = np.array([0.4, 0.6, 0.4, 0.3, 0.45])
    assert D.hysteresis(p).tolist() == [False, True, True, False, False]


def test_short_speech_over_the_other_person_is_a_backchannel_token_and_answers_are_not():
    other = [(0.0, 5.0)]
    words = D.words_from([(2.0, 2.4), (5.2, 5.6), (1.0, 3.5)], other)
    assert [w.text for w in words] == ["mm", "speech", "speech"]  # over-other short / after other stopped / long


class _FakeVad:
    def __init__(self, probs):
        self.probs = probs

    def probabilities(self, audio):
        return self.probs[id(audio)]


def test_the_louder_speaker_leaking_into_the_other_microphone_is_not_counted_as_the_other_speaker():
    n = 40 * D.WINDOW
    loud = np.full(n, 0.5, np.float32)
    quiet = np.full(n, 0.005, np.float32)  # 40 dB lower
    vad = _FakeVad({id(loud): np.ones(40), id(quiet): np.ones(40)})
    a, b = D.two_channel_activity(loud, quiet, vad)
    assert a and not b


def test_split_channels_creates_its_output_folder(tmp_path):
    import soundfile as sf
    stereo = np.stack([np.full(48000, 0.1, np.float32), np.full(48000, -0.2, np.float32)], axis=1)
    sf.write(tmp_path / "x.wav", stereo, 48000)
    a, b = D.split_channels(tmp_path / "x.wav", tmp_path / "new" / "dir")
    ya, ra = sf.read(a); yb, _ = sf.read(b)
    assert ra == 16000 and len(ya) == 16000 and abs(ya.mean() - 0.1) < 1e-2 and abs(yb.mean() + 0.2) < 1e-2


def test_a_soft_backchannel_under_the_talker_is_kept_when_the_microphones_are_well_separated():
    frames = 1000
    n = frames * D.WINDOW
    talker = np.full(n, 0.5, np.float32)
    listener = np.full(n, 0.5 * 10 ** (-70 / 20), np.float32)  # leakage: 70 dB down while only the talker speaks
    bc = slice(500 * D.WINDOW, 520 * D.WINDOW)
    listener[bc] = 0.5 * 10 ** (-18 / 20)                     # a backchannel 18 dB under the talker
    p_talker, p_listener = np.ones(frames), np.zeros(frames)
    p_listener[500:520] = 1.0
    vad = _FakeVad({id(talker): p_talker, id(listener): p_listener})
    a, b = D.two_channel_activity(talker, listener, vad)
    assert len(b) == 1 and abs((b[0][1] - b[0][0]) - 20 * D.WINDOW / D.RATE) < 0.05


def test_speaker_groups_keep_shared_speakers_together_and_validation_takes_small_groups():
    C = D.Conversation
    convs = [C("s1", "", ("a", "b"), ("x", "y"), hours=1.0), C("s2", "", ("a", "b"), ("y", "z"), hours=1.0),
             C("s3", "", ("a", "b"), ("p", "q"), hours=0.4), C("s4", "", ("a", "b"), ("r", "t"), hours=0.2)]
    groups = D.speaker_groups(convs)
    assert groups["s1"] == groups["s2"] and len({groups["s1"], groups["s3"], groups["s4"]}) == 3
    for c in convs:
        c.group = groups[c.name]
    val = D.choose_val_groups(convs, share=0.15)
    # smallest first until 15% of 2.6 h (0.39 h) is covered: 0.2 h is not enough, 0.2 + 0.4 h is; never the biggest group
    assert val == {groups["s4"], groups["s3"]}
