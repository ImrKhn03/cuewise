import json
from pathlib import Path

import pytest
import torch

from model.merge import assemble, candidates, change, choose, markdown, parse_recipe, provenance, search, smart_turn_of, used
from model.weightspace import task_vector

BASE = {"encoder.w": torch.tensor([0.0, 0.0]), "classifier.w": torch.tensor([1.0]), "floor_head.w": torch.tensor([9.0])}
CALLS = {"encoder.w": torch.tensor([2.0, 0.0]), "classifier.w": torch.tensor([3.0]), "floor_head.w": torch.tensor([5.0])}
MEETINGS = {"encoder.w": torch.tensor([0.0, 4.0]), "classifier.w": torch.tensor([1.0]), "floor_head.w": torch.tensor([7.0])}


def _recipe(**over):
    table = {"out": "runs/x", "base": "smart-turn.onnx", "validate": "m/a,m/b",
             "ingredients": {"calls": {"checkpoint": "c.pt", "scale": [0.5, 1.0]}, "meetings": {"checkpoint": "m.pt", "scale": [-0.5, 0.0]}},
             "fresh_heads": ["floor_head"], **over}
    return parse_recipe(table, "x")


def _fake_validate(state):
    """Stands in for train.validate: set "a" likes a large first encoder weight, set "b" a small second one."""
    a, b = float(state["encoder.w"][0]) / 2, 1 - abs(float(state["encoder.w"][1])) / 4
    report = lambda value: {"end_of_turn": {"auroc": value, "false_cutoff_rate": 1 - value}}
    return {"score": (a + b) / 2, "val_sets": {"a": report(a), "b": report(b)}}


def test_recipe_defaults_and_validation():
    recipe = _recipe()
    assert recipe.method == "linear" and recipe.lambdas == (1.0,) and recipe.heads == {"floor_head": "calls"}
    assert recipe.ingredients[1].scales == (-0.5, 0.0)
    with pytest.raises(ValueError, match="Unknown recipe settings: alpha"):
        _recipe(alpha=0.5)
    with pytest.raises(ValueError, match="method must be one of"):
        _recipe(method="average")
    with pytest.raises(ValueError, match="not an ingredient"):
        _recipe(heads={"floor_head": "nobody"})
    with pytest.raises(ValueError, match="merged, not copied"):
        _recipe(heads={"classifier": "calls"})
    with pytest.raises(ValueError, match="needs `checkpoint`"):
        _recipe(ingredients={"calls": {"scale": 1.0}})


def test_fresh_heads_follow_the_kind_of_base():
    onnx = parse_recipe({"out": "o", "base": "b.onnx", "validate": "v", "ingredients": {"a": {"checkpoint": "a.pt"}}}, "r")
    assert onnx.fresh_heads == ("continue_head", "floor_head") and onnx.heads == {"continue_head": "a", "floor_head": "a"}
    checkpoint = parse_recipe({"out": "o", "base": "b.pt", "validate": "v", "ingredients": {"a": {"checkpoint": "a.pt"}}}, "r")
    assert checkpoint.fresh_heads == () and checkpoint.heads == {}  # a checkpoint base has every head: all are merged


def test_linear_candidates_are_every_combination_and_are_capped():
    labels = [c["label"] for c in candidates(_recipe(**{"lambda": [1.0, 0.8]}))]
    assert len(labels) == 8 and "calls×0.5 + meetings×-0.5" in labels and "calls×1 + meetings×0 · λ0.8" in labels
    with pytest.raises(ValueError, match="asks for 8 candidates"):
        candidates(_recipe(**{"lambda": [1.0, 0.8]}, max_candidates=4))
    assert [c["label"] for c in candidates(_recipe(method="soup"))] == ["soup of 2"]
    assert [c["label"] for c in candidates(_recipe(method="ties", density=[0.2, 0.5]))] == ["ties, density 0.2", "ties, density 0.5"]


def test_a_candidate_is_base_plus_scaled_changes_with_heads_copied_whole():
    recipe = _recipe(heads={"floor_head": "meetings"})
    vectors = {n: task_vector(BASE, s, recipe.fresh_heads) for n, s in (("calls", CALLS), ("meetings", MEETINGS))}
    settings = {"scales": {"calls": 0.5, "meetings": -0.5}, "lambda": 1.0}
    state = assemble(BASE, change(recipe, vectors, settings), {"calls": CALLS, "meetings": MEETINGS}, recipe)
    assert state["encoder.w"].tolist() == [1.0, -2.0] and state["classifier.w"].tolist() == [2.0]
    assert state["floor_head.w"].tolist() == [7.0]  # copied from "meetings", never averaged


def test_soup_is_the_average_and_group_factors_apply():
    recipe = _recipe(method="soup", ingredients={"calls": {"checkpoint": "c.pt", "groups": {"classifier": 0.0}}, "meetings": {"checkpoint": "m.pt"}})
    vectors = {n: task_vector(BASE, s, recipe.fresh_heads) for n, s in (("calls", CALLS), ("meetings", MEETINGS))}
    state = assemble(BASE, change(recipe, vectors, candidates(recipe)[0]), {"calls": CALLS, "meetings": MEETINGS}, recipe)
    assert state["encoder.w"].tolist() == [1.0, 2.0]
    assert state["classifier.w"].tolist() == [1.0]  # calls' classifier change dropped; meetings did not change it


def test_choose_takes_the_best_candidate_that_meets_the_guard_rails():
    rows = [{"label": "fast", "score": 0.9, "sets": {"a": 0.99, "b": 0.81}}, {"label": "safe", "score": 0.88, "sets": {"a": 0.9, "b": 0.86}}]
    assert choose(rows, {}) == "fast"
    assert choose(rows, {"b": 0.85}) == "safe" and rows[0]["rejected"] == ["b 0.8100 < 0.85"]
    assert choose(rows, {"a": 0.995}) is None


def test_search_scores_references_and_candidates_and_reports_conflicts():
    recipe = _recipe()
    result = search(recipe, BASE, {"calls": CALLS, "meetings": MEETINGS}, _fake_validate)
    assert [r["label"] for r in result["references"]] == ["base", "calls alone", "meetings alone"]
    assert len(result["candidates"]) == 4
    # calls at full strength helps set "a"; any amount of the meetings change hurts set "b"
    assert result["chosen"] == "calls×1 + meetings×0"
    assert abs(result["interference"]["calls vs meetings"]["cosine"] - 0.0) < 1e-9
    assert set(result["relative_change"]) == {"calls", "meetings"}
    sources = {n: {"checkpoint": f"{n}.pt", "sha256": "0" * 64, "trained_on": None, "same_base": None} for n in ("calls", "meetings")}
    text = markdown(recipe, result, sources)
    assert "**chosen** | calls×1 + meetings×0" in text and "| calls vs meetings | +0.000 |" in text


def test_search_with_a_guard_nobody_meets_chooses_nothing():
    result = search(_recipe(guard={"b": 2.0}), BASE, {"calls": CALLS, "meetings": MEETINGS}, _fake_validate)
    assert result["chosen"] is None and all(row["rejected"] for row in result["candidates"])


def test_a_run_scaled_to_zero_is_not_in_the_build_so_its_data_is_not_listed():
    recipe = _recipe()
    assert used(recipe, {"scales": {"calls": 0.7, "meetings": 0.0}, "lambda": 1.0}) == ["calls"]
    assert used(recipe, {"scales": {"calls": 0.7, "meetings": -0.15}, "lambda": 1.0}) == ["calls", "meetings"]
    assert used(_recipe(method="ties"), {"density": 0.2, "lambda": 1.0}) == ["calls", "meetings"]


def _run(tmp_path, name, start, warm="st.onnx"):
    run = tmp_path / name; run.mkdir()
    torch.save(CALLS, run / "best.pt")
    if start is not None:
        torch.save(start, run / "start.pt")
    (run / "config.json").write_text(json.dumps({"manifests": f"m/{name}", "warm_start": warm}))
    return run


def test_a_checkpoint_base_is_matched_by_the_weights_each_run_started_from(tmp_path):
    torch.save(BASE, tmp_path / "base.pt")
    same, unknown = _run(tmp_path, "same", BASE), _run(tmp_path, "unknown", None)
    table = {"out": str(tmp_path / "o"), "base": str(tmp_path / "base.pt"), "validate": "v",
             "ingredients": {"a": {"checkpoint": str(same / "best.pt")}, "b": {"checkpoint": str(unknown / "best.pt")}}}
    recipe = parse_recipe(table, "r")
    sources = provenance(recipe)
    assert sources["a"]["same_base"] is True and sources["b"]["same_base"] is None  # no start.pt: not recorded
    assert sources["a"]["trained_on"] == "m/same" and len(sources["a"]["sha256"]) == 64
    assert smart_turn_of(recipe, sources) == Path("st.onnx")  # both runs warm-started from the same Smart Turn file
    other = _run(tmp_path, "other", {**BASE, "encoder.w": torch.tensor([0.0, 0.5])}, warm="other.onnx")
    table["ingredients"]["c"] = {"checkpoint": str(other / "best.pt")}
    with pytest.raises(ValueError, match="Ingredient c did not start from the recipe's base"):
        provenance(parse_recipe(table, "r"))


def test_runs_with_different_warm_starts_have_no_smart_turn_to_compare_with(tmp_path):
    recipe = parse_recipe({"out": "o", "base": "b.pt", "validate": "v", "ingredients": {"a": {"checkpoint": "a.pt"}}}, "r")
    assert smart_turn_of(recipe, {"a": {"warm_start": "x.onnx"}, "b": {"warm_start": "y.onnx"}}) is None
    assert smart_turn_of(recipe, {"a": {"warm_start": None}}) is None


def test_heads_from_one_shared_start_can_be_averaged_at_full_strength():
    recipe = _recipe(base="start.pt", heads={"floor_head": "average"})
    vectors = {n: task_vector(BASE, s, recipe.fresh_heads) for n, s in (("calls", CALLS), ("meetings", MEETINGS))}
    state = assemble(BASE, change(recipe, vectors, {"scales": {"calls": 0.5, "meetings": 0.5}, "lambda": 0.6}),
                     {"calls": CALLS, "meetings": MEETINGS}, recipe)
    assert state["floor_head.w"].tolist() == [6.0]             # mean of 5 and 7, not scaled by 0.5 or by λ
    assert torch.allclose(state["encoder.w"], torch.tensor([0.6, 1.2]))  # the body still follows the scales
    with pytest.raises(ValueError, match="needs a checkpoint base"):
        _recipe(heads={"floor_head": "average"})                # Smart Turn's ONNX: the heads' starts are unknown
    with pytest.raises(ValueError, match="cannot be named"):
        _recipe(ingredients={"average": {"checkpoint": "a.pt"}})


def test_a_run_that_continued_another_is_followed_back_to_the_base_and_carries_its_data(tmp_path):
    torch.save(BASE, tmp_path / "base.pt")
    first = _run(tmp_path, "first", BASE)
    second = _run(tmp_path, "second", CALLS)                        # started from the first run's checkpoint
    (second / "config.json").write_text(json.dumps({"manifests": "m/second*2,m/first", "warm_start": None, "init": str(first / "best.pt")}))
    table = {"out": str(tmp_path / "o"), "base": str(tmp_path / "base.pt"), "validate": "v",
             "ingredients": {"repaired": {"checkpoint": str(second / "best.pt")}}}
    recipe = parse_recipe(table, "r")
    sources = provenance(recipe)
    assert sources["repaired"]["same_base"] is True and sources["repaired"]["trained_on"] == "m/second,m/first"
    assert smart_turn_of(recipe, sources) == Path("st.onnx")         # the warm start of the run that began the chain
    torch.save(BASE, second / "start.pt")                            # the record no longer matches the weights it names
    with pytest.raises(ValueError, match="Ingredient repaired did not start from the recipe's base"):
        provenance(parse_recipe(table, "r"))


def test_a_run_that_started_from_a_build_used_as_the_base_needs_no_record_of_that_build(tmp_path):
    build = tmp_path / "adopted"; build.mkdir()                     # a merged build with a refitted head: no config, no start.pt
    torch.save(CALLS, build / "best.pt")
    run = _run(tmp_path, "ladder", CALLS, warm=None)
    (run / "config.json").write_text(json.dumps({"manifests": "m/ladder", "warm_start": None, "init": str(build / "best.pt")}))
    table = {"out": str(tmp_path / "o"), "base": str(build / "best.pt"), "validate": "v", "ingredients": {"ladder": {"checkpoint": str(run / "best.pt")}}}
    assert provenance(parse_recipe(table, "r"))["ladder"]["same_base"] is True
    torch.save(BASE, run / "start.pt")                              # it did not start from the build it names
    with pytest.raises(ValueError, match="did not start from the recipe's base"):
        provenance(parse_recipe(table, "r"))



def test_guard_rails_require_finite_scores_and_all_named_sets():
    rows = [{"label": "missing", "score": .99, "sets": {}},
            {"label": "broken", "score": .98, "sets": {"calls": float("nan")}},
            {"label": "ok", "score": .9, "sets": {"calls": .9}}]
    assert choose(rows, {"calls": .8}) == "ok"
    assert used(_recipe(), {"scales": {"calls": 0., "meetings": 1.}, "lambda": 1.}) == ["calls", "meetings"]
