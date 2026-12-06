import os
from pathlib import Path

import numpy as np
import pytest

from cuewise import Cuewise, ModelError, Policy, Word, suggested_settings
from cuewise.cue import decide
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
    p = Policy(end_of_turn_threshold=0.6, hold_threshold=0.5, barge_in_threshold=0.7)
    assert decide({"end_of_turn": 0.9}, p, agent_speaking=False) == "end_turn"
    assert decide({"end_of_turn": 0.5}, p, agent_speaking=False) == "wait"
    assert decide({"end_of_turn": 0.9, "will_continue": 0.8}, p, agent_speaking=False) == "hold"
    assert decide({"barge_in": 0.9}, p, agent_speaking=True) == "interrupt"
    assert decide({"barge_in": 0.2}, p, agent_speaking=True) == "ignore"
    assert decide({"end_of_turn": 0.99}, p, agent_speaking=True) == "ignore"  # no barge-in head: host decides


def test_policy_rejects_bad_values_and_unknown_toml_keys(tmp_path):
    with pytest.raises(ValueError):
        Policy(end_of_turn_threshold=1.5)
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
