import json
import shutil

import numpy as np
import pytest
import soundfile as sf

import prepare_derived as D


def overlap(**extra):
    return {"id": "s/B/overlap/72.640", "event": "overlap", "onset": 72.64, "decision_time": 73.14, "audio_start": 65.14,
            "audio_end": 73.14, "overlap_class": "barge_in", "audio_path": "perit/audio/x.ch1.flac",
            "ihm_path": "perit/audio/x.ch1.flac", "ihm_source": "perit/audio/x.ch1.flac", **extra}


def test_dense_keeps_the_label_and_ends_each_window_at_its_reaction_time():
    out = D.dense(overlap(), (0.3, 0.5, 1.2))
    assert [r["audio_end"] for r in out] == [72.94, 73.14, 73.84]
    assert all(r["audio_end"] - r["audio_start"] == pytest.approx(8.0) and r["overlap_class"] == "barge_in" for r in out)
    assert [r["reaction_s"] for r in out] == [0.3, 0.5, 1.2] and len({r["id"] for r in out}) == 3
    assert out[1]["audio_start"] == 65.14  # the 0.5 s example is the original decision point


def test_floor_sets_take_only_overlaps_from_each_split(tmp_path):
    pause = {"id": "p", "event": "pause", "end_of_turn": True}
    for split, events in (("train", [overlap(), pause, overlap(id="o2", onset=10.0)]), ("val", [pause, overlap()])):
        D.write(tmp_path / "calls" / f"{split}.jsonl", events)
    counts = D.floor_sets(tmp_path, ("calls",))
    assert counts == {"train": 2 * len(D.FLOOR_OFFSETS_S), "val": len(D.FLOOR_OFFSETS_S)}
    assert {r["event"] for r in D.rows(tmp_path / "floor_dense" / "train.jsonl")} == {"overlap"}


def test_lag_finds_how_far_the_coded_audio_runs_behind():
    rng = np.random.default_rng(0)
    speech = (rng.standard_normal(16000 * 3) * np.repeat(rng.random(30), 1600)).astype(np.float32)  # loud and quiet stretches
    late = np.concatenate([np.zeros(480, np.float32), speech])[: len(speech)]
    assert D.lag(speech, late) == 480 and D.lag(late, speech) == -480 and D.lag(speech, speech) == 0


def test_coded_path_puts_the_codec_next_to_the_audio_folder():
    assert D.coded_path("perit/audio/x.ch0.flac", "g723") == "perit/audio_g723/x.ch0.flac"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("codec", sorted(D.CODECS))
def test_phone_sets_write_aligned_narrowband_audio_and_manifests(tmp_path, codec):
    t = np.arange(16000 * 2) / 16000
    burst = (t > 0.5) & (t < 1.5)  # one second of sound, so a delay in the codec would show
    audio = (0.3 * burst * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 6000 * t))).astype(np.float32)
    (tmp_path / "data" / "perit" / "audio").mkdir(parents=True)
    sf.write(tmp_path / "data" / "perit" / "audio" / "x.ch1.flac", audio, 16000, subtype="PCM_16")
    D.write(tmp_path / "m" / "perit" / "val.jsonl", [overlap(), {**overlap(id="p"), "event": "pause"}])
    counts = D.phone_sets(tmp_path / "m", tmp_path / "data", ("perit",), (codec,))
    assert counts == {"perit_phone": 2, f"perit_{codec}": 2}
    assert all(r["line"] == "landline" for r in D.rows(tmp_path / "m" / "perit_phone" / "val.jsonl"))
    record = D.rows(tmp_path / "m" / f"perit_{codec}" / "val.jsonl")[0]
    assert record["audio_path"] == record["ihm_path"] == f"perit/audio_{codec}/x.ch1.flac"
    coded, rate = sf.read(tmp_path / "data" / record["audio_path"], dtype="float32")
    assert rate == 16000 and len(coded) == len(audio)
    spectrum = np.abs(np.fft.rfft(coded)) / len(coded)
    assert spectrum[6000 * 2] < 0.002 < spectrum[440 * 2]  # the 6 kHz tone is gone, the 440 Hz tone is kept
    loud = np.abs(coded) > 0.05
    assert abs(np.flatnonzero(loud)[0] - 8000) < 400 and abs(np.flatnonzero(loud)[-1] - 24000) < 400  # within 25 ms


def pause(**extra):
    return {"id": "s/A/pause/4.768", "event": "pause", "decision_time": 4.768, "audio_start": 0.0, "audio_end": 4.768,
            "end_of_turn": False, "will_continue": True, "pause_s": 0.9, "overlap_class": None, **extra}


def test_a_pause_read_later_keeps_its_turn_label_and_asks_again_whether_the_speaker_resumes_within_a_second():
    moved = D.later(pause(), 0.2)
    assert moved["audio_end"] == moved["decision_time"] == 4.968 and moved["audio_start"] == 0.0
    assert moved["end_of_turn"] is False and moved["will_continue"] is True and moved["silence_s"] == 0.2
    assert D.later(pause(pause_s=1.9, will_continue=False), 1.0)["will_continue"] is True   # 0.9 s left: now within 1 s
    assert D.later(pause(pause_s=2.5, will_continue=False), 0.2)["will_continue"] is False
    last = D.later(pause(pause_s=None, will_continue=False, end_of_turn=True, decision_time=20.0), 0.5)
    assert last["will_continue"] is False and last["end_of_turn"] is True and last["audio_start"] == 12.5
    assert D.later(pause(will_continue=None), 0.2)["will_continue"] is None   # a set without this label keeps none


def test_a_pause_that_is_over_before_the_later_moment_is_dropped():
    assert D.later(pause(pause_s=0.15), 0.2) is None and D.later(pause(pause_s=0.22), 0.2) is None
    assert D.later(pause(pause_s=0.24), 0.2) is not None


def test_silence_sets_train_on_two_delays_validate_on_one_and_keep_overlaps(tmp_path):
    events = [pause(), pause(id="short", pause_s=0.15), pause(id="mid", pause_s=0.4), overlap()]
    for split in ("train", "val"):
        D.write(tmp_path / "calls" / f"{split}.jsonl", events)
    counts = D.silence_sets(tmp_path, ("calls",))
    assert counts == {"calls_silence/train": 1 + 3, "calls_silence/val": 1 + 2}   # the overlap, then pauses still silent
    train = D.rows(tmp_path / "calls_silence" / "train.jsonl")
    assert sorted(r.get("silence_s", 0) for r in train) == [0, 0.2, 0.2, 0.5]
    assert all(r.get("silence_s", 0.2) == 0.2 for r in D.rows(tmp_path / "calls_silence" / "val.jsonl"))
    assert D.silence_sets(tmp_path, ("calls",), train_delays=(0.2,))["calls_silence/train"] == 1 + 2


def test_what_was_said_in_an_overlap_confirms_or_contradicts_its_label():
    assert D.said([]) == "nothing" and D.said(["Mhmm."]) == "backchannel" and D.said(["Yeah.", "Yeah.", "Right."]) == "backchannel"
    assert D.said(["I", "mean"]) == "short" and D.said(["Well,", "it's", "frequent."]) == "content"
    assert D.confirms("backchannel", "nothing") and D.confirms("backchannel", "backchannel") and D.confirms("barge_in", "content")
    assert not D.confirms("backchannel", "short") and not D.confirms("barge_in", "backchannel") and not D.confirms("overlap_other", "content")


def test_confirmed_sets_keep_only_overlaps_the_transcript_agrees_with(tmp_path):
    import json
    word = lambda text, start: {"word": text, "start": start, "end": start + 0.2, "type": "word"}
    session = {"transcripts": {"a": {"words": [word("Mhmm.", 10.1), word("Wait,", 20.0), word("that", 20.2), word("is", 20.4), word("wrong.", 20.6),
                                               word("I", 30.1)]},
                               "b": {"words": [word("so", 9.0), word("then", 9.5)]}}}
    (tmp_path / "data" / "open_yap" / "sessions").mkdir(parents=True)
    (tmp_path / "data" / "open_yap" / "sessions" / "c1.json").write_text(json.dumps(session))
    event = lambda onset, label, length: overlap(id=f"c1/A/{onset}", session="c1", speaker="A", onset=onset, offset_s=length,
                                                 decision_time=onset + 0.5, audio_end=onset + 0.5, overlap_class=label)
    events = [event(10.0, "backchannel", 0.4), event(20.0, "barge_in", 0.9), event(30.0, "backchannel", 0.3), event(40.0, "backchannel", 0.3), pause()]
    for split in ("train", "val"):
        D.write(tmp_path / "m" / "open_yap" / f"{split}.jsonl", events)
    counts = D.confirmed_sets(tmp_path / "m", tmp_path / "data")
    kept = D.rows(tmp_path / "m" / "open_yap_floor" / "val.jsonl")
    assert counts["val/written"] == len(kept) == 3 * len(D.FLOOR_OFFSETS_S)   # "I" alone contradicts a backchannel label
    assert {r["said"] for r in kept} == {"backchannel", "content", "nothing"}
    assert counts["val/backchannel/short"] == 1 and counts["val/barge_in/content"] == 1


def test_a_large_silence_validation_set_is_cut_to_the_same_sample_every_time(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "VAL_CAP", 3)
    (tmp_path / "calls").mkdir()
    pauses = [{"id": f"c/{i}", "event": "pause", "decision_time": 10.0 + i, "audio_start": 2.0 + i, "audio_end": 10.0 + i,
               "pause_s": 1.5, "end_of_turn": True, "will_continue": False} for i in range(8)]
    D.write(tmp_path / "calls" / "train.jsonl", pauses); D.write(tmp_path / "calls" / "val.jsonl", pauses)
    counts = D.silence_sets(tmp_path, ("calls",), train_delays=(0.2,))
    assert counts == {"calls_silence/train": 8, "calls_silence/val": 3}
    first = [r["id"] for r in D.rows(tmp_path / "calls_silence" / "val.jsonl")]
    D.silence_sets(tmp_path, ("calls",), train_delays=(0.2,))
    assert first == [r["id"] for r in D.rows(tmp_path / "calls_silence" / "val.jsonl")] and len(set(first)) == 3


def test_speaking_rate_counts_syllables_over_the_time_spent_speaking():
    assert [D.syllables(w) for w in ("the", "amigo.", "What's", "table", "made", "I", "hmm")] == [1, 3, 1, 2, 1, 1, 1]
    fast = [{"word": "seven", "start": 1.0 + 0.3 * i, "end": 1.3 + 0.3 * i} for i in range(8)]       # 2 syllables in 0.3 s
    assert abs(D.speaking_rate(fast, 0.0, 8.0) - 2 / 0.3) < 0.01
    held = fast[:-1] + [{"word": "seven", "start": 3.1, "end": 7.9}]                                # the last word is stretched over a pause
    assert abs(D.speaking_rate(held, 0.0, 8.0) - 16 / (7 * 0.3 + 0.7)) < 0.01
    assert D.speaking_rate(fast[:3], 0.0, 8.0) is None                                              # too few words
    assert D.speaking_rate(fast, 2.0, 8.0) is None                                                  # words before the clip do not count


def test_rate_sets_keep_the_pauses_with_enough_speech(tmp_path):
    words = [{"word": "seven", "start": 1.0 + 0.3 * i, "end": 1.3 + 0.3 * i} for i in range(8)]
    (tmp_path / "data" / "yap" / "sessions").mkdir(parents=True)
    (tmp_path / "data" / "yap" / "sessions" / "c1.json").write_text(json.dumps({"transcripts": {"a": {"words": words}, "b": {"words": []}}}))
    base = {"session": "c1", "audio_start": 0.0, "audio_end": 8.0}
    D.write(tmp_path / "yap" / "train.jsonl", [{**base, "id": "1", "event": "pause", "speaker": "A"}, {**base, "id": "2", "event": "pause", "speaker": "B"},
                                               {**base, "id": "3", "event": "overlap", "speaker": "A"}])
    D.write(tmp_path / "yap" / "val.jsonl", [])
    assert D.rate_sets(tmp_path, tmp_path / "data", "yap") == {"yap_rate/train": 1, "yap_rate/val": 0}
    kept = D.rows(tmp_path / "yap_rate" / "train.jsonl")
    assert [r["id"] for r in kept] == ["1"] and abs(kept[0]["speaking_rate"] - 6.667) < 0.01


def test_sample_keeps_the_same_share_of_each_set_every_time(tmp_path):
    D.write(tmp_path / "a" / "train.jsonl", [{"id": f"a{i}"} for i in range(400)])
    D.write(tmp_path / "b" / "train.jsonl", [{"id": f"b{i}"} for i in range(200)])
    counts = D.sample_set(tmp_path, ("a", "b"), 0.25, "mix")
    first = [r["id"] for r in D.rows(tmp_path / "mix" / "train.jsonl")]
    assert counts["mix/train"] == len(first) == counts["a"] + counts["b"]
    assert 70 <= counts["a"] <= 130 and 30 <= counts["b"] <= 70
    D.sample_set(tmp_path, ("a", "b"), 0.25, "mix")
    assert [r["id"] for r in D.rows(tmp_path / "mix" / "train.jsonl")] == first
    assert not (tmp_path / "mix" / "val.jsonl").exists()


def test_echo_moments_carry_both_sides_and_an_agent_alone_moment_needs_a_silent_caller(tmp_path):
    import numpy as np
    import soundfile as sf
    assert D.partner("perit/audio/s1.ch0.flac") == "perit/audio/s1.ch1.flac" and D.partner("x/s1.ch1.flac") == "x/s1.ch0.flac"
    audio = tmp_path / "calls" / "audio"; audio.mkdir(parents=True)
    for name in ("s1.ch0.flac", "s1.ch1.flac", "s2.ch0.flac", "s2.ch1.flac"):
        sf.write(audio / name, np.zeros(16000 * 12, np.float32), 16000)

    class Vad:   # speech only in the caller's track of session s2
        def probabilities(self, samples):
            return np.full(max(1, len(samples) // 512), self.level, np.float32)
    vad = Vad()
    def pause(session, t):
        return {"id": f"calls/{session}/A/pause/{t}", "corpus": "calls", "session": session, "event": "pause", "audio_kind": "own_track",
                "audio_path": f"calls/audio/{session}.ch0.flac", "decision_time": t, "audio_start": t - 8.0, "audio_end": t, "group": "g"}
    overlap = {"id": "calls/s1/B/overlap/5.0/0.3", "corpus": "calls", "session": "s1", "event": "overlap", "overlap_class": "barge_in",
               "audio_path": "calls/audio/s1.ch1.flac", "audio_start": 0.0, "audio_end": 5.3, "reaction_s": 0.3}
    caps = {"agent_alone": 10, "double_talk": 10, "caller_alone": 10}
    vad.level = 0.05
    out = D.echo_rows([pause("s1", 9.0), pause("s2", 10.0)], [overlap], tmp_path, vad, caps)
    kinds = [r["kind"] for r in out]
    assert kinds.count("agent_alone") == 2 and kinds.count("double_talk") == 1 and kinds.count("caller_alone") == 2
    alone = next(r for r in out if r["kind"] == "agent_alone" and r["session"] == "s1")
    assert alone["audio_path"].endswith("s1.ch1.flac") and alone["agent_path"].endswith("s1.ch0.flac")   # the listener is the caller
    assert 8.0 <= alone["audio_end"] <= 8.9 and alone["agent_active"]                                    # the agent is in mid-speech
    talk = next(r for r in out if r["kind"] == "double_talk")
    assert talk["audio_path"].endswith("s1.ch1.flac") and talk["agent_path"].endswith("s1.ch0.flac") and talk["overlap_class"] == "barge_in"
    assert all(r["agent_active"] is False for r in out if r["kind"] == "caller_alone")
    vad.level = 0.9                                                                                      # the listener is speaking
    out = D.echo_rows([pause("s1", 9.0)], [], tmp_path, vad, caps)
    assert [r["kind"] for r in out] == ["caller_alone"] and out[0]["agent_active"] is True



def test_a_ladder_reads_pauses_at_more_delays_under_its_own_name_and_keeps_a_test_split(tmp_path):
    events = [pause(pause_s=None, end_of_turn=True, will_continue=False), pause(id="mid", pause_s=0.9), overlap()]
    for split in ("train", "val", "test"):
        D.write(tmp_path / "calls" / f"{split}.jsonl", events)
    counts = D.silence_sets(tmp_path, ("calls",), train_delays=(0.2, 0.8, 1.6), suffix="ladder", val_delays=(0.2, 0.8))
    assert counts == {"calls_ladder/train": 1 + 3 + 2, "calls_ladder/val": 1 + 2 + 2, "calls_ladder/test": 1 + 2 + 2}
    assert not (tmp_path / "calls_silence").exists()
    late = [r for r in D.rows(tmp_path / "calls_ladder" / "train.jsonl") if r.get("silence_s") == 1.6]
    assert [r["id"].split("+")[1] for r in late] == ["1.6"] and late[0]["end_of_turn"] is True


def test_holdout_divides_validation_speakers_and_never_one_voice_across_both_sides(tmp_path):
    row = lambda session, speaker, n: {"id": f"{session}/{speaker}/{n}", "session": session, "speaker_global": speaker, "event": "pause"}
    val = [row(f"s{i}", f"v{i}{side}", n) for i in range(40) for side in "ab" for n in range(2)]
    val += [row("shared-1", "same-voice", 0), row("shared-1", "x", 0), row("shared-2", "same-voice", 0), row("shared-2", "y", 0)]
    D.write(tmp_path / "calls" / "val.jsonl", val)
    D.write(tmp_path / "calls" / "train.jsonl", [row("t", "t", 0)])
    counts = D.holdout_set(tmp_path, "calls", "calls_held")
    kept, tested = D.rows(tmp_path / "calls_held" / "val.jsonl"), D.rows(tmp_path / "calls_held" / "test.jsonl")
    assert counts["val"] == len(kept) and counts["test"] == len(tested) and len(kept) + len(tested) == len(val)
    assert 10 <= counts["test_sessions"] <= 32 and counts["val_sessions"] + counts["test_sessions"] == 42
    assert not {r["speaker_global"] for r in kept} & {r["speaker_global"] for r in tested}
    assert D.rows(tmp_path / "calls_held" / "train.jsonl") == [row("t", "t", 0)]
    assert D.holdout_set(tmp_path, "calls", "calls_held") == counts
