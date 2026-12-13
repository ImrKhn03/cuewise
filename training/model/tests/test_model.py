import json
import math
import os
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from model.augment import gain, landline, noise, phone_augment, phone_line, short_context, telephone
from model.calibrate import fit_binary
from model.data import IGNORE, PauseDataset, labels
from model.export import OUTPUTS, beside, export
from model.losses import cuewise_loss
from model.metrics import auroc, cutoff_at_recall
from model.network import CuewiseNet, load_checkpoint, net_for
from model.warm_start import load_smart_turn
from model.weightspace import cut_window

SMART_TURN_FP32 = Path.home() / ".cache" / "cuewise" / "smart-turn-v3.2-gpu.onnx"


def test_network_outputs_one_logit_per_binary_head_and_three_floor_logits():
    out = CuewiseNet().eval()(torch.randn(2, 80, 800))
    assert out["end_of_turn"].shape == (2,) and out["will_continue"].shape == (2,) and out["floor"].shape == (2, 3)


def test_a_cut_window_model_takes_the_same_input_and_reads_only_its_last_seconds(tmp_path):
    torch.manual_seed(0)
    whole = CuewiseNet().eval()
    torch.save(cut_window(whole.state_dict(), 3), tmp_path / "cut.pt")
    model = load_checkpoint(tmp_path / "cut.pt").eval()
    assert model.window_seconds == 3 and whole.window_seconds == 8
    x = torch.randn(2, 80, 800)
    earlier = x.clone(); earlier[:, :, :500] = torch.randn(2, 80, 500)   # the first 5 s differ, the last 3 s do not
    later = x.clone(); later[:, :, -1] += 1.0
    with torch.no_grad():
        a, b = model(x), model(earlier)
        assert all(torch.equal(a[head], b[head]) for head in a)           # nothing before the window is read
        assert not torch.equal(model(later)["end_of_turn"], a["end_of_turn"])
        assert not torch.allclose(whole(x)["end_of_turn"], whole(earlier)["end_of_turn"])  # the whole model does read it
        only = net_for(cut_window(whole.state_dict(), 3)).eval()         # the same edit applied to the frames by hand
        only.load_state_dict(cut_window(whole.state_dict(), 3))
        assert torch.allclose(only(x[:, :, -300:])["end_of_turn"], a["end_of_turn"], atol=1e-6)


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
    from cuewise import Cuewise, Policy
    report = export(CuewiseNet(), tmp_path / "cuewise-test", {"end_of_turn": 1.2}, silence_slope=3.0)
    assert report["int8"]["megabytes"] < 10 and report["fp32"]["max_abs_diff_vs_torch"] < 1e-4
    assert report["int8"]["max_abs_diff_vs_torch"] < 0.1
    cw = Cuewise.load(tmp_path / "cuewise-test.int8.onnx")
    assert set(cw.heads) == set(OUTPUTS)
    assert report["silence_slope"] == 2.5 and cw.policy.silence_slope == 2.5  # 3.0 on raw scores / the temperature 1.2
    assert report["float_layers_in_small_file"] == ["/encoder/layers.2/fc2/MatMul", "/encoder/layers.3/fc2/MatMul"]
    import onnx
    kinds = [n.op_type for n in onnx.load(str(tmp_path / "cuewise-test.int8.onnx")).graph.node]
    assert kinds.count("MatMulInteger") > 10 and "DequantizeLinear" in kinds   # 8-bit arithmetic, and 8-bit storage where float
    assert Cuewise.load(tmp_path / "cuewise-test.onnx", policy=Policy(silence_slope=0.0)).policy.silence_slope == 0.0
    cue = cw.predict(np.zeros(16000, np.float32))
    assert cue.end_of_turn is not None and cue.will_continue is not None and cue.barge_in is not None
    assert cue.action in ("end_turn", "hold", "wait")
    agent_talking = cw.predict(np.zeros(16000, np.float32), agent_speaking=True)
    assert agent_talking.action in ("interrupt", "ignore")


def test_a_cut_window_export_keeps_the_runtimes_input_and_carries_its_reply_settings(tmp_path):
    import onnxruntime as ort
    from cuewise import Cuewise, Policy
    torch.manual_seed(0)
    state = cut_window(CuewiseNet().state_dict(), 4)
    model = net_for(state); model.load_state_dict(state)
    report = export(model, tmp_path / "fast", {"end_of_turn": 2.0}, silence_slope=0.5, reply_level=1.1, one_read=(0.8, 4.0))
    assert report["window_seconds"] == 4 and report["fp32"]["max_abs_diff_vs_torch"] < 1e-4
    assert report["silence_slope"] == 0.25 and report["end_of_turn_threshold"] == 0.6341   # sigmoid(1.1 / 2.0)
    assert report["one_read"] == {"end_of_turn_threshold": 0.5987, "silence_slope": 2.0}   # sigmoid(0.8 / 2.0), 4.0 / 2.0
    file = ort.InferenceSession(str(tmp_path / "fast.onnx"))
    assert file.get_inputs()[0].shape[1:] == [80, 800]                       # the runtime's 8 s of features, as before
    assert file.get_modelmeta().custom_metadata_map["cuewise.window_seconds"] == "4"
    x = np.random.default_rng(0).standard_normal((1, 80, 800)).astype(np.float32)
    earlier = x.copy(); earlier[:, :, :400] = 0.0                            # the first 4 s are not read
    assert np.array_equal(file.run(None, {"input_features": x})[0], file.run(None, {"input_features": earlier})[0])
    cw = Cuewise.load(tmp_path / "fast.int8.onnx")
    assert cw.policy.end_of_turn_threshold == 0.6341 and cw.policy.silence_slope == 0.25
    once = Cuewise.load(tmp_path / "fast.int8.onnx", one_read=True).policy     # a host that asks once at each pause
    assert once.end_of_turn_threshold == 0.5987 and once.silence_slope == 2.0
    assert Cuewise.load(tmp_path / "fast.int8.onnx", policy=Policy(end_of_turn_threshold=0.5)).policy.end_of_turn_threshold == 0.5
    assert cw.predict(np.zeros(16000, np.float32), silence_ms=200).action in ("end_turn", "hold", "wait")


def test_side_skills_fitted_on_the_whole_window_are_refused_on_a_cut_model():
    from model.headfit import body_id
    from model.network import head
    whole = CuewiseNet()
    skills = {"noise": {"kind": "binary", "classes": [], "state": head(384, 1).state_dict(), "mean": 0.0, "std": 1.0, "body": body_id(whole)}}
    state = cut_window(whole.state_dict(), 4)
    cut = net_for(state); cut.load_state_dict(state)
    from model.export import Exported
    assert Exported(whole, skills=skills).outputs[-1] == "noise"
    with pytest.raises(ValueError, match="window is cut to 4 s"):
        Exported(cut, skills=skills)


def test_labels_keep_a_teachers_probabilities():
    assert labels({"end_of_turn": True, "will_continue": False})[:2] == (1.0, 0.0)
    end_of_turn, will_continue, floor = labels({"end_of_turn": 0.8312, "will_continue": None})
    assert end_of_turn == 0.8312 and math.isnan(will_continue) and floor == -100


def test_landline_keeps_the_voice_band_and_removes_what_a_phone_line_cannot_carry(tmp_path):
    t = np.arange(16000) / 16000
    voice, hiss = 0.3 * np.sin(2 * np.pi * 1000 * t), 0.3 * np.sin(2 * np.pi * 6000 * t)
    out = landline((voice + hiss).astype(np.float32))
    assert out.shape == (16000,) and out.dtype == np.float32
    level = lambda signal, hz: abs(np.fft.rfft(signal)[hz]) / 8000  # amplitude of a tone at `hz` in a 1 s clip
    assert level(out, 1000) == pytest.approx(0.3, rel=0.05) and level(out, 6000) < 0.01
    assert np.array_equal(out, landline((voice + hiss).astype(np.float32)))  # the same line every time

    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(((voice + hiss) * 20000).astype("<i2").tobytes())
    record = {"id": "p", "event": "pause", "audio_path": "a.wav", "audio_start": 0.0, "audio_end": 1.0, "end_of_turn": True}
    (tmp_path / "m.jsonl").write_text(json.dumps(record) + "\n" + json.dumps({**record, "line": "landline"}))
    ds = PauseDataset(tmp_path / "m.jsonl", tmp_path)
    plain, phone = ds.audio(ds.records[0]), ds.audio(ds.records[1])
    assert level(plain, 6000) > 0.1 and level(phone, 6000) < 0.01


def test_phone_line_varies_from_call_to_call_and_carries_nothing_above_4_khz():
    t = np.arange(16000 * 2) / 16000
    clip = (0.3 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)
    lines = [phone_line(clip, np.random.default_rng(seed)) for seed in range(8)]
    level = lambda signal, hz: abs(np.fft.rfft(signal)[hz * 2]) / 16000  # amplitude of a tone at `hz` in a 2 s clip
    for line in lines:
        assert line.shape == clip.shape and line.dtype == np.float32 and np.isfinite(line).all()
        assert level(line, 6000) < 0.01 and 0.15 < level(line, 1000) < 0.45
    assert len({line.tobytes() for line in lines}) == 8  # no two lines alike
    assert np.array_equal(lines[3], phone_line(clip, np.random.default_rng(3)))  # the same seed gives the same line
    out = phone_augment(clip, np.random.default_rng(0))
    assert out.dtype == np.float32 and len(out) <= len(clip) and np.abs(out).max() <= 1.0
    assert len(phone_line(clip[:100], np.random.default_rng(0))) == 100  # too short for a line: passed through


def test_a_set_with_only_overlap_events_is_scored_on_barge_in_against_backchannel():
    from model.train import evaluate, score

    class Fixed(torch.nn.Module):  # the floor logits are read from the first mel bins, so the test controls them
        complete_head = None
        def forward(self, x):
            return {"end_of_turn": x[:, 0, 0], "will_continue": x[:, 0, 0], "floor": x[:, 0, :3]}

    def item(logits, floor):
        x = torch.zeros(80, 800); x[0, :3] = torch.tensor(logits)
        return {"input_features": x, "end_of_turn": torch.tensor(math.nan), "will_continue": torch.tensor(math.nan),
                "floor": torch.tensor(floor)}
    # two backchannels (class 0), two barge-ins (class 1), one "other" (class 2) that the ranking ignores
    items = [item([2.0, 0.0, 0.0], 0), item([0.5, 0.0, 0.0], 0), item([0.0, 2.0, 0.0], 1), item([1.0, 0.0, 0.0], 1),
             item([0.0, 0.0, 3.0], 2)]
    batch = {k: torch.stack([i[k] for i in items]) for k in items[0]}
    report = evaluate(Fixed(), [batch], torch.device("cpu"))
    assert report["floor"]["auroc_barge_in"] == pytest.approx(0.75)  # one barge-in ranks below one backchannel
    assert score(report) == pytest.approx(0.75)
    turn = {"end_of_turn": {"auroc": 0.9}, "will_continue": {"auroc": 0.7}, "floor": {"auroc_barge_in": 0.2}}
    assert score(turn) == pytest.approx(0.8)  # sets with turn labels keep their score


def test_a_run_can_start_from_a_build_we_already_made(tmp_path):
    import pytest
    from model.network import CuewiseNet
    from model.train import starting_model
    torch.manual_seed(3)
    built = CuewiseNet()
    torch.save(built.state_dict(), tmp_path / "build.pt")
    torch.manual_seed(4)
    model, warm = starting_model(str(tmp_path / "build.pt"), None, complete_head=False)
    assert warm is None
    assert all(torch.equal(value, built.state_dict()[name]) for name, value in model.state_dict().items())   # heads too
    fresh, warm = starting_model(None, None, complete_head=False)
    assert warm is None and not torch.equal(fresh.state_dict()["classifier.0.weight"], built.state_dict()["classifier.0.weight"])
    with pytest.raises(ValueError):
        starting_model(str(tmp_path / "build.pt"), "smart-turn.onnx", complete_head=False)
    with pytest.raises(RuntimeError):                                                                        # a build without the head asked for
        starting_model(str(tmp_path / "build.pt"), None, complete_head=True)


def test_export_file_names_keep_a_version_with_dots():
    assert beside(Path("runs/cuewise-v0.7"), ".int8.onnx") == Path("runs/cuewise-v0.7.int8.onnx")
    assert beside(Path("runs/cuewise-check"), ".onnx") == Path("runs/cuewise-check.onnx")
    assert beside(Path("runs/model.onnx"), ".export.json") == Path("runs/model.export.json")
