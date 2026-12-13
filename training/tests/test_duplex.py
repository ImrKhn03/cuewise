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


def test_conversations_with_another_sets_validation_speaker_are_left_out(tmp_path):
    (tmp_path / "val.jsonl").write_text('{"speaker_global": "s1"}\n{"speaker_global": "s2"}\n{"speaker_global": "s1"}\n')
    held_out = D.val_speakers(tmp_path / "val.jsonl")
    assert held_out == {"s1", "s2"}
    conversations = [D.Conversation("a", "", ("a0", "a1"), ("s1", "s9")), D.Conversation("b", "", ("b0", "b1"), ("s7", "s8")),
                     D.Conversation("c", "", ("c0", "c1"), ("s8", "s2"))]
    assert [c.name for c in D.without_speakers(conversations, held_out)] == ["b"]


def test_a_speaker_is_recognised_across_sets_by_gender_with_job_or_personality_type():
    val = {"gender": "Female", "job": "Freelancer", "mbti": "ENFP"}
    assert D.same_person({"gender": "female", "job": " freelancer ", "mbti": ""}, val)
    assert D.same_person({"gender": "female", "job": "Nurse", "mbti": "enfp"}, val)
    assert not D.same_person({"gender": "male", "job": "Freelancer", "mbti": "ENFP"}, val)
    assert not D.same_person({"gender": "female", "job": "", "mbti": ""}, {"gender": "female", "job": "", "mbti": ""})
    conversations = [D.Conversation("a", "", ("a0", "a1"), profiles=({"gender": "female", "job": "freelancer"}, {})),
                     D.Conversation("b", "", ("b0", "b1"), profiles=({"gender": "male", "job": "Driver"}, {"gender": "female"}))]
    assert [c.name for c in D.without_people(conversations, [val])] == ["b"]


def test_an_open_yap_shard_becomes_one_16_khz_track_per_speaker_and_skips_everything_else(tmp_path, monkeypatch):
    import io, json, tarfile
    import soundfile as sf
    tone = lambda hz: (0.3 * np.sin(2 * np.pi * hz * np.arange(48000) / 48000)).astype(np.float32)
    def add(tar, name, data):
        info = tarfile.TarInfo(name); info.size = len(data); tar.addfile(info, io.BytesIO(data))
    def flac(audio):
        buffer = io.BytesIO(); sf.write(buffer, audio, 48000, format="FLAC"); return buffer.getvalue()
    meta = {"conversation_id": "conv_0a1b", "duration_seconds": 1.0,
            "speakers": {"a": {"speaker_id": "spk_1"}, "b": {"speaker_id": "spk_2"}}}
    shard = tmp_path / "shard.tar"
    with tarfile.open(shard, "w") as tar:
        add(tar, "conv_0a1b.preview.mp3", b"not audio")
        add(tar, "../conv_0a1b.a.flac", flac(tone(440)))
        add(tar, "conv_0a1b.b.flac", flac(tone(880)))
        add(tar, "conv_0a1b.json", json.dumps(meta).encode())
        add(tar, "../../evil.json", b"{}")
    monkeypatch.setattr(D, "DATA_DIR", tmp_path)
    root = tmp_path / "open_yap"
    assert D.convert_open_yap(shard, root) == ["conv_0a1b"]
    assert sorted(f.name for f in root.rglob("*") if f.is_file()) == ["conv_0a1b.ch0.flac", "conv_0a1b.ch1.flac", "conv_0a1b.json"]
    audio, rate = sf.read(root / "audio" / "conv_0a1b.ch1.flac")
    assert rate == 16000 and len(audio) == 16000 and np.argmax(np.abs(np.fft.rfft(audio))) == 880
    (conv,) = D.open_yap_conversations(root)
    assert conv.speakers == ("spk_1", "spk_2") and conv.tracks == ("open_yap/audio/conv_0a1b.ch0.flac", "open_yap/audio/conv_0a1b.ch1.flac")
    assert abs(conv.hours - 1 / 3600) < 1e-9
