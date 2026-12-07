import json
import math
import os
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from model.augment import gain, noise, short_context, telephone
from model.calibrate import fit_binary
from model.data import IGNORE, PauseDataset, labels
from model.export import OUTPUTS, export
from model.losses import cuewise_loss
from model.metrics import auroc, cutoff_at_recall
from model.network import CuewiseNet
from model.warm_start import load_smart_turn

SMART_TURN_FP32 = Path.home() / ".cache" / "cuewise" / "smart-turn-v3.2-gpu.onnx"


def test_network_outputs_one_logit_per_binary_head_and_three_floor_logits():
    out = CuewiseNet().eval()(torch.randn(2, 80, 800))
    assert out["end_of_turn"].shape == (2,) and out["will_continue"].shape == (2,) and out["floor"].shape == (2, 3)


@pytest.mark.skipif(not SMART_TURN_FP32.exists(), reason="Smart Turn fp32 ONNX not cached")
def test_warm_start_reproduces_smart_turn_exactly_and_leaves_only_new_heads_fresh():
    import onnxruntime as ort
    model = CuewiseNet().eval()
    report = load_smart_turn(model, SMART_TURN_FP32)
    assert not report.mismatched and not report.unused
    assert {name.split(".")[0] for name in report.fresh} == {"continue_head", "floor_head"}
    x = np.random.default_rng(0).standard_normal((1, 80, 800)).astype(np.float32)
    ours = torch.sigmoid(model(torch.from_numpy(x))["end_of_turn"]).item()
    theirs = float(ort.InferenceSession(str(SMART_TURN_FP32)).run(None, {"input_features": x})[0].reshape(-1)[0])
    assert abs(ours - theirs) < 1e-4


def test_loss_trains_only_the_heads_each_example_has_labels_for():
    out = {"end_of_turn": torch.zeros(3, requires_grad=True), "will_continue": torch.zeros(3), "floor": torch.zeros(3, 3)}
    batch = {"end_of_turn": torch.tensor([1.0, math.nan, 0.0]), "will_continue": torch.tensor([math.nan] * 3),
             "floor": torch.tensor([IGNORE, 1, IGNORE])}
    total, parts = cuewise_loss(out, batch)
    assert set(parts) == {"end_of_turn", "floor"} and total.requires_grad
    none, empty = cuewise_loss(out, {"end_of_turn": torch.tensor([math.nan] * 3),
                                     "will_continue": torch.tensor([math.nan] * 3), "floor": torch.tensor([IGNORE] * 3)})
    assert empty == {} and float(none) == 0.0


def test_dataset_reads_the_window_ending_at_the_decision_point(tmp_path):
    audio = (np.sin(np.arange(16000 * 3) / 16000 * 2 * np.pi * 220) * 8000).astype("<i2")
    with wave.open(str(tmp_path / "s1.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(audio.tobytes())
    records = [
        {"id": "p", "event": "pause", "audio_path": "mix.wav", "ihm_path": "s1.wav", "audio_start": -5.0,
         "audio_end": 3.0, "end_of_turn": True, "will_continue": False, "overlap_class": None},
        {"id": "o", "event": "overlap", "audio_path": "s1.wav", "ihm_path": None,
         "audio_start": 0.5, "audio_end": 2.5, "end_of_turn": None, "will_continue": None, "overlap_class": "overlap_other"},
    ]
    (tmp_path / "m.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    ds = PauseDataset(tmp_path / "m.jsonl", tmp_path)
    pause, overlap = ds[0], ds[1]
    assert pause["input_features"].shape == (80, 800)
    assert float(pause["end_of_turn"]) == 1.0 and float(pause["will_continue"]) == 0.0 and int(pause["floor"]) == IGNORE
    assert math.isnan(float(overlap["end_of_turn"])) and int(overlap["floor"]) == 2
    assert labels({"overlap_class": "barge_in"})[2] == 1


def test_flac_own_track_is_preferred_once_downloaded_and_unclean_pauses_are_left_out(tmp_path):
    import soundfile as sf
    mix = np.zeros(16000 * 4, np.float32); own = np.full(16000 * 4, 0.25, np.float32)
    sf.write(tmp_path / "mix.flac", mix, 16000); sf.write(tmp_path / "own.flac", own, 16000)
    base = {"event": "pause", "audio_path": "mix.flac", "audio_kind": "headset_mix", "ihm_path": None,
            "audio_start": 1.0, "audio_end": 3.0, "end_of_turn": True, "will_continue": False, "overlap_class": None}
    rows = [{**base, "id": "own", "ihm_source": "own.flac"},
            {**base, "id": "mix", "ihm_source": "not-downloaded.flac"},
            {**base, "id": "unclean", "self_bc_like": True}]
    (tmp_path / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ds = PauseDataset(tmp_path / "m.jsonl", tmp_path)
    assert [r["id"] for r in ds.records] == ["own", "mix"]
    assert ds.audio(ds.records[0]).mean() == pytest.approx(0.25, abs=1e-3)
    assert ds.audio(ds.records[1]).mean() == pytest.approx(0.0, abs=1e-6) and len(ds.audio(ds.records[1])) == 32000


def test_augmentations_keep_length_and_dtype_except_short_context():
    rng = np.random.default_rng(0)
    x = (np.random.default_rng(1).standard_normal(16000 * 4) * 0.1).astype(np.float32)
    for f in (gain, telephone, noise):
        y = f(x, rng)
        assert y.shape == x.shape and y.dtype == np.float32
    assert len(short_context(x, rng, (1.0, 2.0))) <= 16000 * 2


def test_metrics_rank_and_cutoff():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.5, 0.5], [0, 1]) == 0.5
    r = cutoff_at_recall(np.array([0.9, 0.8, 0.7, 0.2, 0.6]), np.array([1, 1, 1, 0, 0]), recall=1.0)
    assert r["threshold"] == pytest.approx(0.7) and r["false_cutoff_rate"] == 0.0


def test_temperature_cools_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000).astype(float)
    logits = (y * 2 - 1) * 2.0 + rng.standard_normal(2000) * 3.0  # right on average, too extreme
    assert fit_binary(logits * 3, y) > 1.5


def test_exported_model_plugs_into_the_runtime_with_every_head(tmp_path):
    from cuewise import Cuewise
    report = export(CuewiseNet(), tmp_path / "cuewise-test", {"end_of_turn": 1.2})
    assert report["int8"]["megabytes"] < 10 and report["fp32"]["max_abs_diff_vs_torch"] < 1e-4
    assert report["int8"]["max_abs_diff_vs_torch"] < 0.1
    cw = Cuewise.load(tmp_path / "cuewise-test.int8.onnx")
    assert set(cw.heads) == set(OUTPUTS)
    cue = cw.predict(np.zeros(16000, np.float32))
    assert cue.end_of_turn is not None and cue.will_continue is not None and cue.barge_in is not None
    assert cue.action in ("end_turn", "hold", "wait")
    agent_talking = cw.predict(np.zeros(16000, np.float32), agent_speaking=True)
    assert agent_talking.action in ("interrupt", "ignore")
