import json
import sys
import wave

import numpy as np
import pytest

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


def test_manifest_repeats_and_per_set_validation_pick_the_best_epoch_on_every_set(tmp_path, monkeypatch):
    from model import train
    assert train.parse_manifests("a,b*3") == [(train.Path("a"), 1), (train.Path("b"), 3)]
    audio = (np.sin(np.arange(16000 * 2) / 16000 * 2 * np.pi * 220) * 8000).astype("<i2")
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(audio.tobytes())
    record = {"event": "pause", "audio_path": "a.wav", "ihm_path": None, "audio_start": 0.0, "audio_end": 2.0,
              "will_continue": None, "overlap_class": None}
    for name, has_val in (("one", True), ("two", True), ("noval", False)):
        (tmp_path / name).mkdir()
        rows = "\n".join(json.dumps({**record, "id": f"{name}{i}", "end_of_turn": i % 2 == 0}) for i in range(2))
        (tmp_path / name / "train.jsonl").write_text(rows)
        (tmp_path / name / "val.jsonl").write_text(rows if has_val else "")
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train", "--manifests", f"{tmp_path / 'one'},{tmp_path / 'two'}*2,{tmp_path / 'noval'}",
                                      "--data-dir", str(tmp_path), "--out", str(run), "--epochs", "1", "--batch", "2",
                                      "--workers", "0", "--device", "cpu"])
    train.main()
    config = json.loads((run / "config.json").read_text())
    assert config["train_examples"] == 2 + 4 + 2 and config["val_sets"] == {"one": 2, "two": 2}
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if '"val"' in l]
    assert set(rows[1]["val_sets"]) == {"one", "two"} and "score" in rows[1]
    md = (run / "report.md").read_text()
    assert "## Validation by set" in md and "| 1 | two |" in md
    # the tools that re-read a run's manifests understand repeats and per-set validation too
    from model import calibrate, evaluate
    monkeypatch.setattr(sys, "argv", ["evaluate", "--run", str(run), "--device", "cpu", "--workers", "0"])
    evaluate.main()
    assert set(json.loads((run / "start.json").read_text())["val_sets"]) == {"one", "two"}
    monkeypatch.setattr(sys, "argv", ["calibrate", "--checkpoint", str(run / "best.pt"), "--manifests", config["manifests"],
                                      "--data-dir", str(tmp_path), "--out", str(run / "calibration.json"), "--device", "cpu"])
    calibrate.main()
    assert "end_of_turn" in json.loads((run / "calibration.json").read_text())["temperatures"]


def test_report_includes_the_test_comparison_with_a_verdict(tmp_path):
    run = make_run(tmp_path)
    m = lambda cut: {"auroc": 0.8, "ece": 0.05, "false_cutoff@80": cut, "false_cutoff@90": cut, "false_cutoff@95": cut}
    (run / "compare-test.json").write_text(json.dumps({"run": "r", "checkpoint": "best.pt", "split": "test", "sets": {
        "ami": {"examples": 10, "turn_ends": 4, "start": m(0.7), "trained": m(0.4),
                "delta": {"auroc": 0.0, "false_cutoff@80": -0.3, "false_cutoff@90": -0.3, "false_cutoff@95": -0.3},
                "ci95": {"unit": "example", "clusters": 3, "auroc": [-0.01, 0.01], "false_cutoff@80": [-0.35, -0.25],
                         "false_cutoff@90": [-0.35, -0.25], "false_cutoff@95": [-0.35, -0.25]}},
        "smart_turn": {"examples": 10, "turn_ends": 5, "start": m(0.04), "trained": m(0.5),
                       "delta": {"auroc": 0.0, "false_cutoff@80": 0.46, "false_cutoff@90": 0.46, "false_cutoff@95": 0.46},
                       "ci95": {"unit": "example", "clusters": 3, "auroc": [-0.01, 0.01], "false_cutoff@80": [0.4, 0.5],
                                "false_cutoff@90": [0.4, 0.5], "false_cutoff@95": [0.4, 0.5]}}}}))
    md = report.markdown(report.write(run))
    assert "Test set ami" in md and ": better." in md and "Test set smart_turn" in md and ": worse." in md
    assert "## Test sets vs Smart Turn v3.2" in md


def test_each_epoch_is_saved_before_validation(tmp_path, monkeypatch):
    from model import train
    audio = (np.sin(np.arange(16000 * 2) / 16000 * 2 * np.pi * 220) * 8000).astype("<i2")
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(audio.tobytes())
    (tmp_path / "m").mkdir()
    rows = "\n".join(json.dumps({"id": str(i), "event": "pause", "audio_path": "a.wav", "ihm_path": None, "audio_start": 0.0,
                                 "audio_end": 2.0, "end_of_turn": i % 2 == 0, "will_continue": None, "overlap_class": None}) for i in range(2))
    for split in ("train", "val"):
        (tmp_path / "m" / f"{split}.jsonl").write_text(rows)
    calls = {"n": 0}
    real = train.validate
    def failing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:  # the epoch-1 validation (call 1 is the starting point)
            raise RuntimeError("validation failed")
        return real(*a, **k)
    monkeypatch.setattr(train, "validate", failing)
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train", "--manifests", str(tmp_path / "m"), "--data-dir", str(tmp_path), "--out", str(run),
                                      "--epochs", "1", "--batch", "2", "--workers", "0", "--device", "cpu"])
    with pytest.raises(RuntimeError):
        train.main()
    assert (run / "last.pt").exists() and (run / "epoch-1.pt").exists()


def test_a_weight_space_build_reports_base_and_chosen_build_per_set_without_epochs(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"manifests": "m/smart_turn,m/perit", "epochs": 1, "batch": 32,
        "warm_start": "smart-turn.onnx", "trained_on": "m/perit,m/smart_turn",
        "merge": {"recipe": "calls-wise", "method": "linear", "chosen": "calls×0.7", "settings": {},
                  "ingredients": {"calls": "runs/v3-pilot/best.pt"}, "heads": {}}}))
    sets = lambda a, b: {"smart_turn": val(*a), "perit": val(*b)}
    rows = [{"epoch": 0, "step": 0, "val": val(0.99, 0.01, 0.5), "val_sets": sets((0.99, 0.01, 0.5), (0.78, 0.50, 0.79))},
            {"epoch": 1, "step": 0, "val": val(0.98, 0.03, 0.9), "val_sets": sets((0.98, 0.03, 0.9), (0.89, 0.25, 0.90))}]
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    report.write(tmp_path)
    md = (tmp_path / "report.md").read_text()
    assert md.startswith("# Weight-space build report") and "Built without training (linear) from: calls" in md
    assert "Validation set perit, base → chosen build: end-of-turn AUROC 0.780 → 0.890" in md and "50.0% → 25.0%" in md
    assert "| Base | perit |" in md and "| Chosen build | perit |" in md and "best epoch" not in md


def test_a_run_that_continued_an_earlier_build_says_so(tmp_path):
    run = make_run(tmp_path)
    config = json.loads((run / "config.json").read_text())
    config.update(warm_start=None, warm_start_loaded=0, init="runs/earlier/best.pt")
    (run / "config.json").write_text(json.dumps(config))
    report.write(run)
    md = (run / "report.md").read_text()
    assert "- Start: the build runs/earlier/best.pt" in md and "vs the build it started from" in md
    assert "random weights" not in md and "untrained" not in md
