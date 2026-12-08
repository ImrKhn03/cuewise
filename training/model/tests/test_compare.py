import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from model.compare import cutoff, fast_auroc, paired_bootstrap
from model.data import PauseDataset
from model.metrics import auroc


def test_fast_auroc_matches_the_reference_including_ties():
    rng = np.random.default_rng(0)
    scores = np.round(rng.random(500), 2)  # many ties
    labels = rng.random(500) < 0.4
    assert abs(fast_auroc(scores, labels) - auroc(scores, labels)) < 1e-12
    assert fast_auroc(np.array([0.3, 0.3]), np.array([True, True])) is None


def test_cutoff_is_measured_at_the_threshold_that_catches_the_recall_target():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.65, 0.1])
    labels = np.array([True, True, True, True, False, False])
    assert cutoff(scores, labels, 0.5) == 0.0   # threshold 0.75 (median of turn ends): no negative reaches it
    assert cutoff(scores, labels, 1.0) == 0.5   # threshold 0.6 lets the 0.65 negative through


def test_paired_bootstrap_brackets_a_clear_improvement_and_resamples_sessions():
    rng = np.random.default_rng(1)
    labels = rng.random(2000) < 0.5
    start = rng.random(2000)
    trained = np.where(labels, 0.6, 0.4) + rng.normal(0, 0.1, 2000)
    sessions = [f"s{i % 30}" for i in range(2000)]
    ci = paired_bootstrap(start, trained, labels, sessions, resamples=200)
    assert ci["unit"] == "session" and ci["clusters"] == 30
    assert ci["auroc"][0] > 0.3 and ci["false_cutoff@90"][1] < -0.3
    assert paired_bootstrap(start, trained, labels, ["a"] * 2000, resamples=50)["unit"] == "example"


def test_smart_turn_parquet_clips_load_whole_and_left_padded(tmp_path):
    buffers = []
    for value in (0.1, 0.2):
        b = io.BytesIO(); sf.write(b, np.full(16000 * 2, value, np.float32), 16000, format="FLAC"); buffers.append(b.getvalue())
    (tmp_path / "st").mkdir()
    pq.write_table(pa.table({"audio": [{"bytes": x, "path": f"{i}.flac"} for i, x in enumerate(buffers)]}), tmp_path / "st" / "t.parquet")
    rows = [{"id": f"c{i}", "event": "pause", "audio_path": "st/t.parquet", "audio_row": i, "end_of_turn": bool(i),
             "will_continue": None, "overlap_class": None} for i in range(2)]
    (tmp_path / "m.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ds = PauseDataset(tmp_path / "m.jsonl", tmp_path)
    assert len(ds.audio(ds.records[1])) == 32000 and abs(ds.audio(ds.records[1]).mean() - 0.2) < 1e-3
    assert ds[0]["input_features"].shape == (80, 800) and float(ds[1]["end_of_turn"]) == 1.0


def test_parquet_clips_are_read_from_their_own_small_row_group(tmp_path):
    from model.data import read_parquet_clip
    buffers = []
    for i in range(20):
        b = io.BytesIO(); sf.write(b, np.full(1600, i / 100, np.float32), 16000, format="FLAC"); buffers.append(b.getvalue())
    path = tmp_path / "small.parquet"
    pq.write_table(pa.table({"audio": [{"bytes": x, "path": f"{i}.flac"} for i, x in enumerate(buffers)]}), path, row_group_size=8)
    assert pq.ParquetFile(path).num_row_groups == 3
    for row in (0, 7, 8, 19, 13):
        assert abs(read_parquet_clip(path, row).mean() - row / 100) < 1e-3


def test_blend_endpoints_are_smart_turn_and_the_trained_model_and_new_heads_stay_trained():
    import torch
    from model.blend import blend
    from model.network import CuewiseNet
    torch.manual_seed(0); start = CuewiseNet().state_dict()
    torch.manual_seed(1); trained = CuewiseNet().state_dict()
    zero, one, half = blend(start, trained, 0.0), blend(start, trained, 1.0), blend(start, trained, 0.5)
    shared = next(k for k in trained if not k.startswith(("continue_head", "floor_head")) and torch.is_floating_point(trained[k]))
    new = next(k for k in trained if k.startswith("continue_head"))
    assert torch.equal(zero[shared], start[shared]) and torch.equal(one[shared], trained[shared])
    assert torch.allclose(half[shared], (start[shared] + trained[shared]) / 2)
    assert torch.equal(zero[new], trained[new])


def test_eot_bench_clips_are_cut_at_the_decision_point(tmp_path):
    b = io.BytesIO(); sf.write(b, np.concatenate([np.full(16000, 0.1, np.float32), np.full(16000, 0.3, np.float32)]), 16000, format="FLAC")
    (tmp_path / "e").mkdir()
    pq.write_table(pa.table({"audio": [{"bytes": b.getvalue(), "path": "x.flac"}]}), tmp_path / "e" / "v.parquet")
    row = {"id": "t", "event": "pause", "audio_path": "e/v.parquet", "audio_row": 0, "clip_end": 0.5,
           "end_of_turn": False, "will_continue": None, "overlap_class": None}
    (tmp_path / "m.jsonl").write_text(json.dumps(row) + "\n" + json.dumps({**row, "id": "u", "clip_end": None}))
    ds = PauseDataset(tmp_path / "m.jsonl", tmp_path)
    cut, whole = ds.audio(ds.records[0]), ds.audio(ds.records[1])
    assert len(cut) == 8000 and abs(cut.mean() - 0.1) < 1e-3 and len(whole) == 32000
