import torch

from model import skills
from model.skills import SKILLS, fit_head, gather, label_of, measure, pick, save, targets


def test_labels_come_from_the_record_and_english_is_the_smart_turn_corpus():
    assert label_of("language", {"corpus": "smart_turn"}) == "eng"
    assert label_of("language", {"corpus": "smart_turn_others", "language": "tur"}) == "tur"
    assert label_of("language", {"corpus": "perit"}) is None
    assert label_of("rate", {"speaking_rate": 4.2}) == 4.2 and label_of("rate", {}) is None
    assert label_of("phone_line", {"corpus": "perit"}) == 0.0   # labelled by what is done to the clip
    assert label_of("complete", {"corpus": "smart_turn", "end_of_turn": True}) == 1.0     # Smart Turn's label means just that
    assert label_of("complete", {"corpus": "smart_turn_hin", "end_of_turn": False}) == 0.0
    assert label_of("complete", {"corpus": "perit", "end_of_turn": True}) is None         # on calls it means "finished the turn"


def test_pick_keeps_labelled_records_caps_each_class_and_is_the_same_every_time():
    records = ([{"id": f"h{i}", "language": "hin"} for i in range(9)] + [{"id": f"t{i}", "language": "tur"} for i in range(2)]
               + [{"id": "x", "corpus": "perit"}])
    chosen = pick(records, "language", per_class=3, limit=None)
    assert sorted(label_of("language", r) for r in chosen) == ["hin"] * 3 + ["tur"] * 2
    assert [r["id"] for r in chosen] == [r["id"] for r in pick(list(reversed(records)), "language", 3, None)]
    assert len(pick(records, "language", per_class=3, limit=4)) == 4
    assert len(pick(records, "phone_line", per_class=None, limit=None)) == 12   # every clip can be used


def _clusters(n, centres, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % len(centres)
    return torch.stack([centres[i] for i in y]) + 0.3 * torch.randn(n, centres.shape[1], generator=g), y


def test_a_head_learns_classes_a_yes_no_fact_and_a_number_from_summaries():
    centres = torch.eye(8)[:3] * 3
    result = fit_head("classes", _clusters(300, centres), _clusters(90, centres, 1), ["a", "b", "c"], epochs=15)
    assert result["metrics"]["accuracy"] > 0.95 and set(result["metrics"]["recall"]) == {"a", "b", "c"}
    x, y = _clusters(300, centres[:2]); xv, yv = _clusters(90, centres[:2], 1)
    yes_no = fit_head("binary", (x, y.float()), (xv, yv.float()), [], epochs=15)
    assert yes_no["metrics"]["auroc"] > 0.95
    g = torch.Generator().manual_seed(2)
    x = torch.randn(400, 8, generator=g); value = 4.0 + 1.5 * x[:, 0]
    number = fit_head("number", (x[:300], value[:300]), (x[300:], value[300:]), [], epochs=40)
    m = number["metrics"]
    assert m["correlation"] > 0.9 and m["mean_error"] < m["mean_error_of_always_average"]
    assert abs(number["mean"] - 4.0) < 0.5 and number["std"] > 1.0


def test_measure_reports_chance_for_the_classes_present():
    outputs = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
    m = measure("classes", outputs, torch.tensor([0, 1, 1]), ["a", "b", "c"])
    assert m["chance"] == 0.5 and m["recall"] == {"a": 1.0, "b": 0.5} and abs(m["accuracy"] - 2 / 3) < 1e-6


def test_gather_labels_each_variant_and_reads_a_clip_only_once(tmp_path, monkeypatch):
    calls = []
    def fake_summarize(model, dataset, device, workers=0):
        calls.append(dataset.augment)
        return {"pooled": torch.full((len(dataset.records), 4), 1.0 if dataset.augment else 0.0)}
    monkeypatch.setattr(skills, "summarize", fake_summarize)
    monkeypatch.setattr(skills, "body_id", lambda model: "body")
    records = [{"id": "a"}, {"id": "b"}]
    x, y = gather(None, "phone_line", records, tmp_path, [], tmp_path / "cache", "cpu", 0)
    # as recorded and through a wideband app codec: not a phone line; a simulated line and a real phone codec: a phone line
    assert calls == [None, skills.wide_codec, skills.phone_line, skills.narrow_codec]
    assert y.tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] and x[:, 0].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    gather(None, "phone_line", records, tmp_path, [], tmp_path / "cache", "cpu", 0)
    assert len(calls) == 4                                           # the second time comes from the cache
    x, y = gather(None, "noise", records, tmp_path, [], tmp_path / "cache", "cpu", 0)
    assert y.tolist() == [0.0, 0.0, 1.0, 1.0] and calls[4:] == [None, skills.loud_noise]
    assert targets("language", [{"language": "tur"}, {"corpus": "smart_turn"}], None, ["eng", "tur"]).tolist() == [1, 0]
    assert {name: skill.kind for name, skill in SKILLS.items()} == {"language": "classes", "phone_line": "binary", "noise": "binary", "rate": "number",
                                                                "complete": "binary", "request_stable": "binary"}


def test_saving_a_skill_keeps_the_others(tmp_path):
    save(tmp_path / "skills.pt", "language", {"kind": "classes"})
    both = save(tmp_path / "skills.pt", "rate", {"kind": "number"})
    assert set(both) == {"language", "rate"} and set(torch.load(tmp_path / "skills.pt")) == {"language", "rate"}


def test_the_check_on_recordings_uses_where_a_clip_comes_from_as_its_answer(tmp_path, monkeypatch):
    import argparse, json
    for name, n, split in (("calls", 5, "val"), ("hindi_calls", 3, "val")):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{split}.jsonl").write_text("".join(json.dumps({"id": f"{name}{i}", "corpus": name}) + "\n" for i in range(n)))
    args = argparse.Namespace(real_clean="", real_line="", real_classes=f"eng={tmp_path / 'calls'};hin={tmp_path / 'hindi_calls'}")
    groups = skills.real_groups(args, "classes", ["eng", "fra", "hin"])
    assert [answer for answer, _ in groups] == [0, 2]
    # a body whose summary says which set a clip is from, and a head that answers eng for one and hin for the other
    monkeypatch.setattr(skills, "summarize", lambda model, dataset, device, workers=0: {
        "pooled": torch.tensor([[1.0, 0.0, 0.0] if r["corpus"] == "calls" else [0.0, 0.0, 1.0] for r in dataset.records])})
    result = skills.real_check(None, lambda x: x, "classes", groups, ["eng", "fra", "hin"], tmp_path, "cpu", 0, limit=4)
    assert result["n"] == 7 and result["accuracy"] == 1.0 and result["recall"] == {"eng": 1.0, "hin": 1.0}
    assert abs(result["chance"] - 1 / 3) < 1e-9
    binary = argparse.Namespace(real_clean="a", real_line="b,c", real_classes="")
    assert skills.real_groups(binary, "binary", []) == [(0.0, "a"), (1.0, "b,c")] and skills.real_groups(binary, "classes", ["eng"]) == []
    try:
        skills.real_groups(argparse.Namespace(real_clean="", real_line="", real_classes="tam=x"), "classes", ["eng"])
        assert False
    except ValueError as error:
        assert "tam" in str(error)


def test_fitted_skills_ship_as_extra_outputs_of_the_exported_model(tmp_path):
    import numpy as np
    import onnxruntime as ort
    import pytest
    from model.export import LANGUAGES_KEY, OUTPUTS, export
    from model.headfit import body_id
    from model.network import N_FRAMES, N_MELS, CuewiseNet, head
    torch.manual_seed(0)
    model = CuewiseNet()
    def entry(kind, classes=(), mean=0.0, std=1.0):
        return {"state": head(384, max(1, len(classes))).state_dict(), "kind": kind, "classes": list(classes), "mean": mean, "std": std,
                "body": body_id(model), "metrics": {}}
    fitted = {"rate": entry("number", mean=4.0, std=0.7), "language": entry("classes", ("eng", "hin", "spa")), "phone_line": entry("binary"),
              "complete": entry("binary")}
    report = export(model, tmp_path / "with-skills", skills=fitted)
    assert report["outputs"] == [*OUTPUTS, "language", "phone_line", "speaking_rate", "sentence_complete"]
    assert report["languages"] == ["eng", "hin", "spa"]
    assert report["fp32"]["max_abs_diff_vs_torch"] < 1e-4 and max(report["fp32"]["max_abs_diff_by_output"].values()) < 1e-3
    for suffix in (".onnx", ".int8.onnx"):
        session = ort.InferenceSession(str(tmp_path / f"with-skills{suffix}"), providers=["CPUExecutionProvider"])
        assert session.get_modelmeta().custom_metadata_map[LANGUAGES_KEY] == "eng,hin,spa"
        out = dict(zip(report["outputs"], session.run(None, {"input_features": np.zeros((2, N_MELS, N_FRAMES), np.float32)})))
        assert out["language"].shape == (2, 3) and np.allclose(out["language"].sum(axis=1), 1.0, atol=1e-4)
        assert out["phone_line"].shape == (2,) and 0.0 <= float(out["phone_line"][0]) <= 1.0
        assert out["speaking_rate"].shape == (2,) and 1.0 < float(out["speaking_rate"][0]) < 7.0   # around the mean of 4
    from cuewise import Cuewise
    cw = Cuewise.load(tmp_path / "with-skills.int8.onnx")
    cue = cw.predict(np.zeros(16000, np.float32))
    assert cw.languages == ("eng", "hin", "spa") and cue.language in cw.languages and 1 / 3 <= cue.language_probability <= 1.0
    assert cue.end_of_turn is not None and 0.0 <= cue.phone_line <= 1.0 and 1.0 < cue.speaking_rate < 7.0 and cue.noise is None
    assert 0.0 <= cue.sentence_complete <= 1.0
    other = CuewiseNet()                                                                           # another body: its summaries differ
    with pytest.raises(ValueError, match="fit it again"):
        export(other, tmp_path / "wrong-body", skills=fitted)


def test_stability_requires_explicit_labels_and_real_checks_never_use_test(tmp_path):
    import pytest
    assert label_of("request_stable", {"end_of_turn": True}) is None
    assert label_of("request_stable", {"request_stable": False}) is False
    (tmp_path / "test.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="validation"):
        skills.real_check(None, None, "binary", [(1, str(tmp_path))], [], tmp_path, "cpu", 0, 10)
