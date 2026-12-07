import json
import sys
import wave

import numpy as np

from model import report


def val(eot_auroc, cutoff, cont_auroc):
    return {"end_of_turn": {"n": 10, "auroc": eot_auroc, "ece": 0.05, "false_cutoff_rate": cutoff},
            "will_continue": {"n": 10, "auroc": cont_auroc, "ece": 0.05, "false_cutoff_rate": 0.6},
            "floor": {"n": 4, "accuracy": 0.5, "recall_backchannel": 0.7, "recall_barge_in": 0.6, "recall_other": 0.0}}


def make_run(tmp_path, with_start=True):
    (tmp_path / "config.json").write_text(json.dumps({"manifests": "m/ami", "epochs": 3, "batch": 32, "lr": 5e-5,
        "head_lr": 1e-3, "device": "mps", "seed": 1, "train_examples": 100, "val_examples": 20,
        "warm_start": "smart-turn.onnx", "warm_start_loaded": 79}))
    rows = [{"step": 1, "epoch": 1, "loss": 3.1, "end_of_turn": 1.4, "will_continue": 0.7, "floor": 1.0, "elapsed_s": 10}]
    if with_start:
        rows.append({"epoch": 0, "step": 0, "val": val(0.80, 0.50, 0.50)})
    rows += [{"epoch": 1, "step": 50, "val": val(0.81, 0.47, 0.75)},
             {"step": 100, "epoch": 2, "loss": 1.6, "end_of_turn": 0.4, "will_continue": 0.6, "floor": 0.6, "elapsed_s": 7200},
             {"epoch": 2, "step": 100, "val": val(0.824, 0.45, 0.767)},
             {"epoch": 3, "step": 150, "val": val(0.822, 0.46, 0.766)}]
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return tmp_path


def test_report_compares_the_best_epoch_with_the_starting_point(tmp_path):
    r = report.write(make_run(tmp_path))
    assert r["best_epoch"] == 2 and r["completed_epochs"] == 3 and r["start_is_smart_turn"]
    assert abs(r["vs_start"]["eot_false_cutoff"] - (-0.05)) < 1e-9 and abs(r["vs_start"]["eot_auroc"] - 0.024) < 1e-9
    md = (tmp_path / "report.md").read_text()
    assert "| 0 (start) |" in md and "| 2 (best) |" in md and "Smart Turn v3.2 (the warm start)" in md
    assert "-5.0 pp (fewer)" in md and "Plateau" in md and "2.0 h" in md


def test_report_says_improvement_is_unknown_without_a_starting_point_until_start_json_exists(tmp_path):
    run = make_run(tmp_path, with_start=False)
    assert "improvement over the start is unknown" in report.markdown(report.write(run))
    (run / "start.json").write_text(json.dumps({"val": val(0.80, 0.50, 0.50)}))
    r = report.write(run)
    assert r["epochs"][0]["eot_false_cutoff"] == 0.50 and r["vs_start"] is not None


def test_training_logs_epoch_zero_and_writes_a_report(tmp_path, monkeypatch):
    from model import train
    audio = (np.sin(np.arange(16000 * 3) / 16000 * 2 * np.pi * 220) * 8000).astype("<i2")
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(audio.tobytes())
    record = {"event": "pause", "audio_path": "a.wav", "ihm_path": None, "audio_start": 0.0, "audio_end": 3.0,
              "will_continue": False, "overlap_class": None}
    manifest = tmp_path / "m"; manifest.mkdir()
    for split in ("train", "val"):
        (manifest / f"{split}.jsonl").write_text("\n".join(json.dumps({**record, "id": str(i), "end_of_turn": i % 2 == 0})
                                                           for i in range(2)))
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train", "--manifests", str(manifest), "--data-dir", str(tmp_path), "--out", str(run),
                                      "--epochs", "1", "--batch", "2", "--workers", "0", "--device", "cpu"])
    train.main()
    epochs = [json.loads(l)["epoch"] for l in (run / "metrics.jsonl").read_text().splitlines() if '"val"' in l]
    assert epochs == [0, 1] and (run / "report.md").exists()
    assert json.loads((run / "report.json").read_text())["best_epoch"] == 1
