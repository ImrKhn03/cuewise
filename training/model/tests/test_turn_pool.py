"""Tests for model.turn_pool: the probe leaves the model's outputs alone, and the readouts are fitted per conversation."""
import json
from pathlib import Path

import numpy as np
import onnxruntime
import pytest

from model import turn_pool as T


def test_summaries_pool_the_last_frames_at_each_scale():
    frames = np.arange(400 * 384, dtype=np.float32).reshape(400, 384)
    vector = T.summaries(frames, np.full(384, 7.0), np.full(64, 8.0), np.full(64, 9.0))
    assert len(vector) == sum(T.BLOCKS.values())
    np.testing.assert_array_equal(vector[:384], frames[-1])
    np.testing.assert_allclose(vector[384:768], frames[-12:].mean(axis=0))
    np.testing.assert_allclose(vector[T.columns("frames")][-384:], frames[-200:].mean(axis=0))
    assert set(vector[T.columns("pool")]) == {7.0}
    assert set(vector[-128:-64]) == {8.0} and set(vector[-64:]) == {9.0}


def test_ridge_readout_ranks_a_linear_rule():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 20))
    y = (x @ rng.normal(size=20) > 0).astype(float)
    w = T.ridge(x, y, 1.0)
    assert T.auroc(T.score(x, w), y) > 0.97


def test_heavy_shrinkage_falls_back_to_the_free_column():
    rng = np.random.default_rng(2)
    base = rng.normal(size=3000)
    y = (base + 0.5 * rng.normal(size=3000) > 0).astype(float)
    x = np.hstack([rng.normal(size=(3000, 30)), base[:, None]])
    w = T.ridge(x, y, 1e9, free=1)
    assert np.abs(w[:-2]).max() < 1e-4
    assert T.auroc(T.score(x, w), y) == pytest.approx(T.auroc(base, y), abs=1e-4)


def test_every_conversation_lands_in_one_fold():
    sessions = np.array(["a", "b", "a", "c", "b", "a"])
    fold = T.folds(sessions)
    assert all(len(set(fold[sessions == s])) == 1 for s in set(sessions))


def test_training_rows_keep_at_most_the_cap_per_conversation(tmp_path):
    (tmp_path / "manifests" / "set").mkdir(parents=True)
    (tmp_path / "a.flac").write_bytes(b"x")
    rows = [{"id": f"r{i}", "event": "pause", "split": "train", "end_of_turn": bool(i % 2), "session": f"s{i % 3}",
             "pause_s": 0.5, "audio_path": "a.flac"} for i in range(30)]
    rows += [{"id": "short", "event": "pause", "split": "train", "end_of_turn": True, "session": "s0",
              "pause_s": 0.1, "audio_path": "a.flac"},
             {"id": "missing", "event": "pause", "split": "train", "end_of_turn": True, "session": "s9",
              "pause_s": 0.5, "audio_path": "gone.flac"}]
    (tmp_path / "manifests" / "set" / "train.jsonl").write_text("\n".join(map(json.dumps, rows)))
    kept = T.training_rows(tmp_path, "set", per_session=4)
    assert len(kept) == 12 and {r["session"] for r in kept} == {"s0", "s1", "s2"}
    assert not {"short", "missing"} & {r["id"] for r in kept}


@pytest.mark.skipif(not Path(T.PARENT).is_file(), reason="parent graph is not on this machine")
def test_probe_keeps_every_original_output():
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    parent = onnxruntime.InferenceSession(str(T.PARENT), options, providers=["CPUExecutionProvider"])
    probe = onnxruntime.InferenceSession(T.probe_graph(T.PARENT).SerializeToString(), options,
                                         providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1)
    feeds = {"input_features": rng.normal(size=(1, 80, 800)).astype(np.float32),
             "agent_features": np.full((1, 80, 800), -1.5, np.float32)}
    names = [o.name for o in parent.get_outputs()]
    for a, b in zip(parent.run(names, feeds), probe.run(names, feeds)):
        np.testing.assert_array_equal(a, b)
    frames = probe.run([T.FRAMES], feeds)[0]
    assert frames.shape == (1, 400, 384)
