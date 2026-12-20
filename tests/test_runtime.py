import math
import os
from pathlib import Path

import numpy as np
import pytest

from cuewise import Cuewise, ModelError, Policy, Word, suggested_settings
from cuewise.cue import decide, reply_after_ms
from cuewise.models import MODELS, resolve, sha256
from cuewise.runtime import MODEL_RATE, WINDOW, resample, to_float, window

STAND_IN = Path(os.environ.get("CUEWISE_STAND_IN", Path.home() / ".cache" / "cuewise" / "smart-turn-v3.2.onnx"))
needs_model = pytest.mark.skipif(not STAND_IN.exists(), reason="stand-in model not cached")


def test_pcm_bytes_int16_and_float_all_become_float32():
    pcm = (np.array([0, 16384, -32768], dtype="<i2")).tobytes()
    assert np.allclose(to_float(pcm), [0, 0.5, -1.0])
    assert np.allclose(to_float(np.array([16384], dtype=np.int16)), [0.5])
    assert to_float(np.array([0.25], dtype=np.float64)).dtype == np.float32


def test_telephone_audio_is_resampled_to_16k_and_windowed_to_8s():
    tone = np.sin(np.arange(8000) / 8000 * 2 * np.pi * 300).astype(np.float32)  # 1 s at 8 kHz
    assert len(resample(tone, 8000)) == MODEL_RATE
    assert len(window(np.ones(100, dtype=np.float32))) == WINDOW
    assert window(np.arange(WINDOW + 5, dtype=np.float32))[0] == 5  # keeps the end


def test_policy_actions_follow_thresholds_and_agent_state():
    p = Policy(end_of_turn_threshold=0.6, hold_threshold=0.5, max_hold_ms=1500, barge_in_threshold=0.7)
    assert decide({"end_of_turn": 0.9}, p, agent_speaking=False) == "end_turn"
    assert decide({"end_of_turn": 0.5}, p, agent_speaking=False) == "wait"
    assert decide({"end_of_turn": 0.9, "will_continue": 0.8}, p, agent_speaking=False) == "hold"
    assert decide({"barge_in": 0.9}, p, agent_speaking=True) == "interrupt"
    assert decide({"barge_in": 0.2}, p, agent_speaking=True) == "ignore"
    assert decide({"end_of_turn": 0.99}, p, agent_speaking=True) == "ignore"  # no barge-in head: host decides


def test_a_long_silence_counts_towards_replying_when_the_policy_has_a_slope():
    plain, sloped = Policy(end_of_turn_threshold=0.6), Policy(end_of_turn_threshold=0.6, silence_slope=2.0)
    unsure = {"end_of_turn": 0.3}
    assert decide(unsure, plain, False, silence_ms=5000) == "wait"      # no slope: only the score counts
    assert decide(unsure, sloped, False) == "wait"                      # the host does not say how long the silence is
    needed = (math.log(0.6 / 0.4) - math.log(0.3 / 0.7)) / 2.0 * 1000   # 626 ms
    assert decide(unsure, sloped, False, silence_ms=needed - 5) == "wait"
    assert decide(unsure, sloped, False, silence_ms=needed + 5) == "end_turn"
    assert reply_after_ms(unsure, sloped) == math.ceil(needed) and reply_after_ms(unsure, plain) is None
    assert decide(unsure, sloped, False, silence_ms=reply_after_ms(unsure, sloped)) == "end_turn"
    assert decide({"end_of_turn": 0.9}, sloped, False) == "end_turn" and reply_after_ms({"end_of_turn": 0.9}, sloped) == 0
    assert reply_after_ms({"end_of_turn": 0.05}, sloped) > reply_after_ms(unsure, sloped)   # surer of "not finished": longer
    assert math.isfinite(reply_after_ms({"end_of_turn": 0.0}, sloped))
    assert decide({"barge_in": 0.2, "end_of_turn": 0.9}, sloped, True, silence_ms=5000) == "ignore"  # the agent's turn


@pytest.mark.parametrize("ms", [0, 224, 512, 800, 1499, 1500])
@pytest.mark.parametrize("finish", [.01, .4, .95])
def test_continuation_cannot_change_default_action_or_deadline(ms, finish):
    policy = Policy(end_of_turn_threshold=.81, silence_slope=3.)
    scores = {"end_of_turn":finish}
    expected = decide(scores, policy, False, ms)
    assert policy.max_hold_ms == 0 and expected != "hold"
    for continuation in (0., .5, 1.):
        cue = dict(scores, will_continue=continuation)
        assert decide(cue, policy, False, ms) == expected
        assert reply_after_ms(cue, policy) == reply_after_ms(scores, policy)


def test_a_hold_gives_way_once_the_silence_has_lasted_max_hold_ms():
    p = Policy(end_of_turn_threshold=0.6, silence_slope=2.0, max_hold_ms=1500)
    finished_but_held = {"end_of_turn": 0.9, "will_continue": 0.8}
    assert decide(finished_but_held, p, False) == "hold" and decide(finished_but_held, p, False, silence_ms=1499) == "hold"
    assert decide(finished_but_held, p, False, silence_ms=1500) == "end_turn" and reply_after_ms(finished_but_held, p) == 1500
    unfinished = {"end_of_turn": 0.1, "will_continue": 0.8}
    assert decide(unfinished, Policy(end_of_turn_threshold=0.6), False, silence_ms=1500) == "wait"


def test_policy_rejects_bad_values_and_unknown_toml_keys(tmp_path):
    with pytest.raises(ValueError):
        Policy(end_of_turn_threshold=1.5)
    with pytest.raises(ValueError):
        Policy(silence_slope=-1.0)
    sloped = tmp_path / "sloped.toml"
    sloped.write_text("[cuewise]\nsilence_slope = 2.3\n")
    assert Policy.from_toml(sloped) == Policy(silence_slope=2.3) and Policy().silence_slope is None
    good = tmp_path / "cuewise.toml"
    good.write_text("[cuewise]\nend_of_turn_threshold = 0.7\nmax_hold_ms = 900\n")
    assert Policy.from_toml(good) == Policy(end_of_turn_threshold=0.7, max_hold_ms=900)
    bad = tmp_path / "bad.toml"
    bad.write_text("[cuewise]\nend_of_turn_treshold = 0.7\n")
    with pytest.raises(ValueError, match="Unknown cuewise settings"):
        Policy.from_toml(bad)


def test_unknown_model_names_and_offline_cache_misses_are_refused(tmp_path, monkeypatch):
    with pytest.raises(ModelError, match="Unknown model"):
        resolve("no-such-model", tmp_path)
    monkeypatch.setenv("CUEWISE_OFFLINE", "1")
    with pytest.raises(ModelError, match="CUEWISE_OFFLINE"):
        resolve("smart-turn-v3.2", tmp_path)


def test_a_cached_file_with_the_wrong_checksum_is_discarded(tmp_path, monkeypatch):
    (tmp_path / "smart-turn-v3.2.onnx").write_bytes(b"not a model")
    monkeypatch.setenv("CUEWISE_OFFLINE", "1")
    with pytest.raises(ModelError):
        resolve("smart-turn-v3.2", tmp_path)
    assert not (tmp_path / "smart-turn-v3.2.onnx").exists()


def test_suggested_settings_stay_in_safe_bands():
    fast = [Word("w", i * 0.2, i * 0.2 + 0.15) for i in range(20)]  # 300 words per minute
    s = suggested_settings(fast, next_answer="digits")
    assert s.tts_speed == 1.15 and s.stt_end_of_turn_ms == 700 and "zero" in s.keyword_hints
    assert suggested_settings().tts_speed == 1.0


@needs_model
def test_stand_in_loads_by_path_and_scores_speech_then_silence():
    assert sha256(STAND_IN) == MODELS["smart-turn-v3.2"].sha256
    cw = Cuewise.load(STAND_IN)
    assert cw.heads  # inferred from the model's outputs
    s = cw.session(sample_rate=8000)
    s.push_audio((np.sin(np.arange(8000 * 2) / 8000 * 2 * np.pi * 220) * 8000).astype(np.int16))
    cue = s.at_pause()
    assert cue.action in ("end_turn", "wait") and 0.0 <= next(iter(cue.as_dict().values())) <= 1.0
    assert cue.inference_ms > 0


class FakeSession:
    """Stands in for an ONNX model file with the side skills and the echo skill."""
    answers = {"end_of_turn": [0.2], "will_continue": [0.1], "barge_in": [0.9, 0.05], "backchannel": [0.05], "echo": [0.0],
               "language": [[0.1, 0.7, 0.2]], "phone_line": [0.8], "noise": [0.3], "speaking_rate": [4.5],
               "sentence_complete": [0.6]}
    inputs = ("input_features", "agent_features")
    metadata = {"cuewise.languages": "eng,hin,spa"}

    def __init__(self, *args, **kwargs):
        self.feeds = []

    def get_inputs(self):
        return [type("Input", (), {"name": name}) for name in self.inputs]

    def get_outputs(self):
        return [type("Output", (), {"name": name}) for name in self.answers]

    def get_modelmeta(self):
        return type("Meta", (), {"custom_metadata_map": self.metadata})

    def run(self, names, feeds):
        self.feeds.append(feeds)
        return [np.asarray(value, dtype=np.float32) for value in self.answers.values()]


@pytest.fixture
def fake(monkeypatch):
    import cuewise.runtime as runtime
    monkeypatch.setattr(runtime.ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(FakeSession, "answers", dict(FakeSession.answers))
    return Cuewise(Path("cuewise-test.onnx"), None, Policy())


def voice(seconds: float, pitch: float = 220.0) -> np.ndarray:
    return (0.3 * np.sin(np.arange(int(MODEL_RATE * seconds)) / MODEL_RATE * 2 * np.pi * pitch)).astype(np.float32)


def test_a_model_with_side_skills_names_the_language_and_reports_line_noise_and_rate(fake):
    assert fake.hears_agent and fake.languages == ("eng", "hin", "spa") and fake.skills == ("phone_line", "noise", "speaking_rate",
                                                                                           "sentence_complete")
    assert fake.heads == ("end_of_turn", "will_continue", "barge_in", "backchannel", "echo")
    cue = fake.predict(voice(2.0))
    assert cue.language == "hin" and cue.language_probability == pytest.approx(0.7)
    assert cue.phone_line == pytest.approx(0.8) and cue.noise == pytest.approx(0.3) and cue.speaking_rate == pytest.approx(4.5)
    assert cue.sentence_complete == pytest.approx(0.6)   # a fact about the words: it does not decide the turn
    assert cue.as_dict()["language"] == "hin" and cue.action == "wait"
    assert set(fake.probabilities(voice(1.0))) == set(fake.heads)          # the heads only, as before


def test_the_silence_slope_comes_from_the_model_file_unless_the_host_sets_one(fake, monkeypatch):
    assert fake.policy.silence_slope == 0.0 and "reply_after_ms" not in fake.predict(voice(1.0)).as_dict()  # as before
    monkeypatch.setattr(FakeSession, "metadata", {**FakeSession.metadata, "cuewise.silence_slope": "2.5"})
    own = Cuewise(Path("cuewise-test.onnx"), None, Policy())
    assert own.policy.silence_slope == 2.5
    assert Cuewise(Path("cuewise-test.onnx"), None, Policy(silence_slope=0.0)).policy.silence_slope == 0.0
    cue = own.predict(voice(2.0), silence_ms=200)       # end_of_turn 0.2 against 0.5: log-odds 1.386 short, 555 ms
    assert cue.action == "wait" and cue.reply_after_ms == 555
    assert own.predict(voice(2.0), silence_ms=555).action == "end_turn"
    session = own.session()
    session.push_audio(voice(1.0))
    assert session.at_pause(silence_ms=600).action == "end_turn" and session.at_pause().action == "wait"
    session.agent_speaking(True)
    assert session.tick(silence_ms=600).reply_after_ms is None
    with pytest.raises(ValueError):
        own.predict(voice(1.0), silence_ms=-1)


def test_a_host_that_asks_once_gets_the_pair_measured_for_asking_once_when_the_file_has_one(fake, monkeypatch):
    both = {**FakeSession.metadata, "cuewise.end_of_turn_threshold": "0.65", "cuewise.silence_slope": "0.3",
            "cuewise.one_read.end_of_turn_threshold": "0.7", "cuewise.one_read.silence_slope": "2.0"}
    monkeypatch.setattr(FakeSession, "metadata", both)
    again = Cuewise(Path("cuewise-test.onnx"), None, Policy())
    once = Cuewise(Path("cuewise-test.onnx"), None, Policy(), one_read=True)
    assert (again.policy.end_of_turn_threshold, again.policy.silence_slope) == (0.65, 0.3)
    assert (once.policy.end_of_turn_threshold, once.policy.silence_slope) == (0.7, 2.0)
    host = Cuewise(Path("cuewise-test.onnx"), None, Policy(silence_slope=1.0), one_read=True)   # the host's own value stays
    assert (host.policy.end_of_turn_threshold, host.policy.silence_slope) == (0.7, 1.0)
    monkeypatch.setattr(FakeSession, "metadata", {k: v for k, v in both.items() if "one_read" not in k})
    only = Cuewise(Path("cuewise-test.onnx"), None, Policy(), one_read=True)                    # no second pair: the only one
    assert (only.policy.end_of_turn_threshold, only.policy.silence_slope) == (0.65, 0.3)


def test_the_end_of_turn_threshold_comes_from_the_model_file_unless_the_host_sets_one(fake, monkeypatch):
    assert Policy().end_of_turn_threshold is None and Policy().threshold == 0.5
    assert fake.policy.end_of_turn_threshold == 0.5                       # a file that names none: as before
    monkeypatch.setattr(FakeSession, "metadata", {**FakeSession.metadata, "cuewise.end_of_turn_threshold": "0.15",
                                                  "cuewise.silence_slope": "2.0"})
    own = Cuewise(Path("cuewise-test.onnx"), None, Policy())
    assert own.policy.end_of_turn_threshold == 0.15 and own.policy.silence_slope == 2.0
    assert own.predict(voice(2.0)).action == "end_turn"                   # end_of_turn 0.2 is over the file's 0.15
    host = Cuewise(Path("cuewise-test.onnx"), None, Policy(end_of_turn_threshold=0.6))
    assert host.policy.end_of_turn_threshold == 0.6 and host.policy.silence_slope == 2.0
    assert host.predict(voice(2.0)).action == "wait"                      # the host's 0.6 wins
    monkeypatch.setattr(FakeSession, "metadata", {**FakeSession.metadata, "cuewise.end_of_turn_threshold": "1.5"})
    with pytest.raises(ValueError, match="end_of_turn_threshold"):       # a broken file is refused, not obeyed
        Cuewise(Path("cuewise-test.onnx"), None, Policy())


def test_barge_setting_with_file_default_custom_policy_and_toml(fake, monkeypatch, tmp_path):
    assert fake.policy.barge_in_threshold == .7
    assert decide({"barge_in": .6}, Policy(), True) == "ignore"
    path = Path("fake.onnx")
    key = "cuewise.recommended_barge_in_threshold"
    monkeypatch.setattr(FakeSession, "metadata", {key: "0.5"})
    for once in (True, False):
        model = Cuewise(path, None, Policy(reply_timeout_ms=900), one_read=once)
        assert model.policy.barge_in_threshold == .5
        assert decide({"barge_in": .6}, model.policy, True) == "interrupt"
    config = tmp_path / "settings.toml"
    config.write_text("[cuewise]\nbarge_in_threshold = 0.7\n")
    assert Cuewise(path, None, Policy.from_toml(config)).policy.barge_in_threshold == .7
    assert Cuewise(path, None, Policy(barge_in_threshold=0.)).policy.barge_in_threshold == 0.
    monkeypatch.setattr(FakeSession, "metadata", {key: "nan"})
    with pytest.raises(ValueError, match="barge_in_threshold"):
        Cuewise(path, None, Policy())


def test_an_echo_is_not_an_interruption(fake):
    p = Policy(barge_in_threshold=0.7, echo_threshold=0.5)
    assert decide({"barge_in": 0.9, "echo": 0.1}, p, agent_speaking=True) == "interrupt"
    assert decide({"barge_in": 0.9, "echo": 0.8}, p, agent_speaking=True) == "ignore"
    assert decide({"end_of_turn": 0.9, "echo": 0.8}, p, agent_speaking=False) == "end_turn"   # only while the agent speaks
    with pytest.raises(ValueError):
        Policy(echo_threshold=1.2)
    assert fake.predict(voice(1.0), agent_speaking=True).action == "interrupt"
    FakeSession.answers["echo"] = [0.9]
    assert fake.predict(voice(1.0), agent_speaking=True, agent_audio=voice(1.0)).action == "ignore"
    for reference in (None, np.zeros(MODEL_RATE), np.r_[voice(.2), np.zeros(8 * MODEL_RATE)]):
        cue = fake.predict(voice(1.0), agent_speaking=True, agent_audio=reference)
        assert cue.action == "interrupt" and cue.echo == pytest.approx(.9)


def test_the_agents_audio_is_kept_on_the_callers_clock(fake):
    s = fake.session(sample_rate=8000, agent_sample_rate=MODEL_RATE)
    s.agent_speaking(True)
    s.push_agent_audio(voice(1.0))                       # one second of speech, handed over at once
    s.push_audio(np.zeros(4000, dtype=np.int16))         # half a second of the call goes by (8 kHz)
    assert len(s._agent) == MODEL_RATE // 2 and np.allclose(s._agent, voice(1.0)[: MODEL_RATE // 2])
    assert len(s._queued) == MODEL_RATE // 2             # the rest has not played yet
    s.push_audio(np.zeros(8000, dtype=np.int16))         # another second: the speech ends, then the agent is silent
    assert len(s._agent) == len(s._audio) == MODEL_RATE * 3 // 2 and not s._agent[MODEL_RATE:].any() and not len(s._queued)
    s.tick()
    feeds = fake._session.feeds[-1]
    assert feeds["agent_features"].shape == feeds["input_features"].shape == (1, 80, 800)
    assert not np.allclose(feeds["agent_features"], fake._silence if fake._silence is not None else 0)
    s.push_agent_audio(voice(5.0))
    s.agent_speaking(False)                              # cut off: what has not played never will
    s.push_audio(np.zeros(8000, dtype=np.int16))
    assert not s._agent[-MODEL_RATE:].any()
    s.reset()
    assert not len(s._agent) and not len(s._audio) and s.at_pause().action == "wait"
    assert fake._session.feeds[-1]["agent_features"] is fake._silence       # an agent that says nothing


def test_a_known_delay_to_the_callers_loudspeaker_shifts_the_agents_audio(fake):
    with pytest.raises(ValueError):
        fake.session(agent_delay_ms=5000)
    s = fake.session(agent_delay_ms=500)
    s.push_agent_audio(voice(1.0))
    s.push_audio(np.zeros(MODEL_RATE, dtype=np.float32))                    # one second passes
    captured = {}
    fake.predict = lambda audio, rate, **kw: captured.update(kw) or "cue"
    assert s.tick() == "cue"
    heard = captured["agent_audio"]                      # the caller has heard only the first half second of it
    assert len(heard) == MODEL_RATE // 2 and np.allclose(heard, voice(1.0)[: MODEL_RATE // 2])


@needs_model
def test_a_model_without_the_echo_skill_ignores_agent_audio():
    cw = Cuewise.load(STAND_IN)
    assert not cw.hears_agent and cw.languages == () and cw.skills == ()
    s = cw.session()
    s.push_agent_audio(voice(1.0))
    s.push_audio(voice(2.0, 300.0))
    cue = s.tick()
    assert cue.echo is None and cue.language is None and cue.action in ("end_turn", "wait")


def test_timeout_is_a_hard_deadline_even_for_low_scores_and_holds():
    scores = {"end_of_turn": 0.01, "will_continue": 0.91}
    p = Policy(end_of_turn_threshold=0.6529, silence_slope=0.2872, max_hold_ms=1500)
    assert reply_after_ms(scores, p) == 1500
    assert decide(scores, p, False, 1499) == "hold"
    assert decide(scores, p, False, 1500) == "end_turn"
    assert decide(scores, p, True, 1500) == "ignore"
    assert reply_after_ms(scores, Policy(reply_timeout_ms=900)) == 900
    with pytest.raises(ValueError):
        Policy(reply_timeout_ms=-1)


def test_ring_buffer_wrap_and_long_chunk_are_equivalent_to_the_last_window():
    from cuewise.runtime import _AudioHistory
    history = _AudioHistory(13)
    expected = np.empty(0, np.float32)
    for n in [2, 8, 7, 0, 13, 67, 1, 9]:
        chunk = np.arange(n, dtype=np.float32)
        expected = np.concatenate([expected, chunk])[-13:]
        history.append(chunk)
        np.testing.assert_array_equal(history.snapshot(), expected)


def test_quick_pause_reuses_caller_audio_and_preserves_full_agent_path(fake):
    session = fake.session()
    session.push_audio(voice(.2))
    from types import SimpleNamespace
    endpoint = SimpleNamespace(heads=("end_of_turn", "will_continue"),
                               predict=lambda audio, rate, silence_ms: (len(audio), rate, silence_ms))
    assert session.quick_pause(endpoint, 200) == (3200, 16000, 200)
    session.agent_speaking(True)
    with pytest.raises(ValueError, match="tick"):
        session.quick_pause(endpoint)
    assert session.tick().echo == 0.
