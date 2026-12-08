import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from model.data import PauseDataset
from model.losses import cuewise_loss
from model.network import CuewiseNet, load_checkpoint
from model.warm_start import load_smart_turn

SMART_TURN_FP32 = Path.home() / ".cache" / "cuewise" / "smart-turn-v3.2-gpu.onnx"


def _wav(path):
    audio = (np.sin(np.arange(16000 * 2) / 16000 * 2 * np.pi * 220) * 8000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(audio.tobytes())


def _rows(corpus, n=2):
    return "\n".join(json.dumps({"id": f"{corpus}{i}", "corpus": corpus, "event": "pause", "audio_path": "a.wav", "ihm_path": None,
                                 "audio_start": 0.0, "audio_end": 2.0, "end_of_turn": i % 2 == 0, "will_continue": None,
                                 "overlap_class": None}) for i in range(n))


def test_complete_corpora_move_their_label_to_the_complete_head(tmp_path):
    _wav(tmp_path / "a.wav")
    (tmp_path / "m.jsonl").write_text(_rows("smart_turn") + "\n" + _rows("ami"))
    ds = PauseDataset(tmp_path / "m.jsonl", tmp_path, complete_corpora=("smart_turn",))
    st, ami = ds[0], ds[2]
    assert math.isnan(float(st["end_of_turn"])) and float(st["complete"]) == 1.0
    assert float(ami["end_of_turn"]) == 1.0 and math.isnan(float(ami["complete"]))
    plain = PauseDataset(tmp_path / "m.jsonl", tmp_path)[0]  # default: old behaviour
    assert float(plain["end_of_turn"]) == 1.0 and math.isnan(float(plain["complete"]))


def test_loss_trains_the_complete_head_only_where_labelled():
    out = {"end_of_turn": torch.zeros(2), "will_continue": torch.zeros(2), "floor": torch.zeros(2, 3),
           "complete": torch.zeros(2, requires_grad=True)}
    batch = {"end_of_turn": torch.tensor([math.nan, 1.0]), "will_continue": torch.tensor([math.nan] * 2),
             "floor": torch.tensor([-100, -100]), "complete": torch.tensor([1.0, math.nan])}
    total, parts = cuewise_loss(out, batch)
    assert set(parts) == {"end_of_turn", "complete"} and total.requires_grad


def test_checkpoints_with_and_without_the_complete_head_load(tmp_path):
    torch.save(CuewiseNet().state_dict(), tmp_path / "old.pt")
    torch.save(CuewiseNet(complete_head=True).state_dict(), tmp_path / "new.pt")
    assert load_checkpoint(tmp_path / "old.pt").complete_head is None
    assert "complete" in load_checkpoint(tmp_path / "new.pt").eval()(torch.randn(1, 80, 800))


@pytest.mark.skipif(not SMART_TURN_FP32.exists(), reason="Smart Turn fp32 ONNX not cached")
def test_complete_head_starts_as_smart_turns_own_head():
    model = CuewiseNet(complete_head=True).eval()
    report = load_smart_turn(model, SMART_TURN_FP32)
    assert not any(n.startswith("complete_head") for n in report.fresh)
    out = model(torch.randn(2, 80, 800))
    assert torch.allclose(out["complete"], out["end_of_turn"])


def test_training_with_complete_from_validates_and_reports_the_complete_head(tmp_path, monkeypatch):
    from model import train
    _wav(tmp_path / "a.wav")
    for name in ("ami", "smart_turn"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "train.jsonl").write_text(_rows(name))
        (tmp_path / name / "val.jsonl").write_text(_rows(name))
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train", "--manifests", f"{tmp_path / 'ami'},{tmp_path / 'smart_turn'}", "--data-dir", str(tmp_path),
                                      "--out", str(run), "--epochs", "1", "--batch", "2", "--workers", "0", "--device", "cpu",
                                      "--complete-from", "smart_turn"])
    train.main()
    last = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if '"val"' in l][-1]
    assert last["val_sets"]["smart_turn"]["complete"]["n"] == 2 and last["val_sets"]["smart_turn"]["end_of_turn"]["n"] == 0
    assert last["val_sets"]["ami"]["end_of_turn"]["n"] == 2
    assert load_checkpoint(run / "best.pt").complete_head is not None
