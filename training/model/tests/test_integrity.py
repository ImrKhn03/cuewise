import json
from pathlib import Path

import numpy as np
import pytest
import torch

from model.integrity import SplitGuard, dataset_key, fingerprint, training_sources
from model.live_search import body_vector, Bench
from model.replay import load_reads


def test_folds_and_derived_manifests_are_checked_against_the_original_call(tmp_path):
    guard = SplitGuard([{"id": "x", "session": "call", "corpus": "calls", "speaker_global": "a"}])
    folder = tmp_path / "data"
    folder.mkdir()
    for row in ({"id": "x"}, {"session": "call", "id": "x+0.2"}, {"speaker_global": "a", "session": "other"}):
        (folder / "train.jsonl").write_text(json.dumps(dict(row, corpus="calls")))
        with pytest.raises(ValueError, match="overlap"):
            guard.check({folder / "train.jsonl"})
    (folder / "train.jsonl").write_text(json.dumps({"session": "new", "corpus": "calls"}))
    guard.check({folder / "train.jsonl"})


def test_parquet_rows_are_independent_and_missing_history_fails_closed(tmp_path):
    guard = SplitGuard([{"audio_path": "a.parquet", "audio_row": 1, "session": "source"}])
    f = tmp_path / "train.jsonl"
    f.write_text(json.dumps({"audio_path": "a.parquet", "audio_row": 2, "session": "source"}))
    guard.check([f])
    with pytest.raises(ValueError, match="history"):
        guard.checkpoint(tmp_path / "unknown.pt")


def test_refits_keep_parent_training_sources(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"manifests": "m/a*2"}))
    child = tmp_path / "child"
    child.mkdir()
    (child / "report.json").write_text(json.dumps({"checkpoint": str(tmp_path / "best.pt"), "manifests": "m/b"}))
    assert training_sources(child / "best.pt") == {Path("m/a/train.jsonl"), Path("m/b/train.jsonl")}


def test_wrong_body_and_different_window_cannot_be_merged():
    with pytest.raises(ValueError, match="incompatible"):
        body_vector({"encoder.w": torch.zeros(2)}, {"encoder.w": torch.zeros(3)})
    with pytest.raises((KeyError, ValueError)):
        Bench.__new__(Bench).reads({"echo.w": torch.zeros(3)})


def test_cache_rejects_changed_model_audio_order_labels_and_legacy(tmp_path):
    source = tmp_path / "clip.wav"
    source.write_bytes(b"a")
    rows = [{"id": "a", "audio_path": "clip.wav"}, {"id": "b"}]
    before = dataset_key(rows, tmp_path)
    source.write_bytes(b"abc")
    assert dataset_key(rows, tmp_path) != before
    cache = tmp_path / "reads.npz"
    np.savez(cache, a=[1, 2])
    with pytest.raises(ValueError, match="stale"):
        load_reads(cache, {}, rows)
    np.savez(cache, a=[1, 2], _key=fingerprint({}, rows))
    assert list(load_reads(cache, {}, rows)["a"]) == [1, 2]
    for identity, records in (({"model": "new"}, rows), ({}, rows[::-1]), ({}, [dict(rows[0], end_of_turn=True), rows[1]])):
        with pytest.raises(ValueError, match="stale"):
            load_reads(cache, identity, records)


def test_endpoint_prunes_unused_reference_and_keeps_policy(tmp_path):
    import onnx
    from onnx import helper as h
    from model.endpoint import extract
    fields = lambda name: h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])
    inputs = ["input_features", "agent_features"]
    outputs = ["end_of_turn", "will_continue", "echo"]
    nodes = [h.make_node("Identity", [inputs[int(name == "echo")]], [name]) for name in outputs]
    model = h.make_model(h.make_graph(nodes, "test", list(map(fields, inputs)), list(map(fields, outputs))))
    h.set_model_props(model, {"cuewise.silence_slope": "0.5", "cuewise.languages": "hin,eng"})
    source, target = tmp_path / "full.onnx", tmp_path / "small.onnx"
    onnx.save(model, source)
    extract(source, target)
    small = onnx.load(target)
    assert [i.name for i in small.graph.input] == ["input_features"]
    assert [o.name for o in small.graph.output] == outputs[:2]
    assert len(small.graph.node) == 2
    assert {m.key: m.value for m in small.metadata_props} == {"cuewise.silence_slope": "0.5"}
    with pytest.raises(FileExistsError):
        extract(source, source)


def test_saved_search_results_bind_checkpoint_and_manifests(tmp_path):
    from model.integrity import record_sources
    checkpoint = tmp_path / "scale-best.pt"
    source = tmp_path / "train.jsonl"
    source.write_bytes(b"{}")
    checkpoint.write_bytes(b"weights")
    record_sources(checkpoint, {source})
    assert training_sources(checkpoint) == {source.resolve()}
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed training"):
        training_sources(checkpoint)
    checkpoint.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="provenance"):
        training_sources(checkpoint)


def test_base_gate_uses_amended_criteria():
    from model.base_gate import gates
    reference = {"perit_silence": {"cutoffs_at_300ms": .22}, "pooled": {"cutoffs_at_300ms": .56}}
    candidate = {"perit_silence": {"cutoffs_at_300ms": .20}, "pooled": {"cutoffs_at_300ms": .57},
                 "smart_turn": {"auroc": .97}, "smart_turn_hin": {"auroc": .99}}
    assert all(gates(candidate, reference).values())
    candidate["smart_turn_hin"]["auroc"] = .96
    candidate["pooled"]["cutoffs_at_300ms"] = .571
    assert gates(candidate, reference) == dict(support=True, pooled=False, smart_turn=True, smart_turn_hin=False)
