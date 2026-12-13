import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from model.merge import parse_recipe, provenance, smart_turn_of
from model.outside import onnx_arrays, pair, state


def _base() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {"encoder.q.weight": torch.randn(4, 6), "encoder.k.weight": torch.randn(4, 6), "encoder.square.weight": torch.randn(5, 5),
            "pool_attention.0.bias": torch.randn(3), "classifier.0.bias": torch.randn(3), "continue_head.0.bias": torch.randn(3)}


def _body(base):
    return {name: tensor for name, tensor in base.items() if not name.startswith("continue_head")}


def _exported(tuned: dict[str, torch.Tensor]) -> list[np.ndarray]:
    """As another exporter would store a fine-tune: no usable names, another order, linear weights as W^T."""
    arrays = [t.numpy().T.copy() if t.ndim == 2 else t.numpy().copy() for t in tuned.values()]
    return arrays[::-1]


def _onnx_file(path, arrays: list[np.ndarray]):
    tensors = [numpy_helper.from_array(a, name=f"val_{i}") for i, a in enumerate(arrays)]
    graph = helper.make_graph([], "g", [], [], initializer=tensors)
    onnx.save(helper.make_model(graph), str(path))
    return path


def test_pair_finds_each_tensor_without_names():
    base = _body(_base())
    tuned = {name: tensor + 0.01 * torch.randn_like(tensor) for name, tensor in base.items()}
    paired, share = pair(base, _exported(tuned))
    assert set(paired) == set(base) and all(torch.allclose(paired[name], tuned[name]) for name in base)
    assert 0 < share < 0.03  # a fine-tune stays close to its base


def test_pair_refuses_a_file_that_is_not_a_fine_tune_of_the_base():
    base = _body(_base())
    stranger = {name: torch.randn_like(tensor) for name, tensor in base.items()}
    with pytest.raises(ValueError, match="not a fine-tune"):
        pair(base, _exported(stranger))
    with pytest.raises(ValueError, match="No tensor of shape"):
        pair(base, _exported({"only": torch.randn(4, 6)}))
    far = {name: tensor * 1.5 for name, tensor in base.items()}  # every tensor still pairs off, but the file is far away
    with pytest.raises(ValueError, match="away from the base"):
        pair(base, _exported(far))


def test_onnx_arrays_reads_float_tensors_stored_in_the_file(tmp_path):
    path = _onnx_file(tmp_path / "m.onnx", [np.ones((2, 3), np.float32), np.arange(4, dtype=np.int64), np.float32(2.0).reshape(())])
    arrays = onnx_arrays(path)
    assert len(arrays) == 1 and arrays[0].shape == (2, 3)  # integer constants and scalars are not weights

    outside_file = TensorProto(name="w", data_type=TensorProto.FLOAT, dims=[2], data_location=TensorProto.EXTERNAL)
    onnx.save(helper.make_model(helper.make_graph([], "g", [], [], initializer=[outside_file])), str(tmp_path / "e.onnx"))
    with pytest.raises(ValueError, match="outside the file"):
        onnx_arrays(tmp_path / "e.onnx")


def test_state_keeps_the_heads_an_outside_file_does_not_have(tmp_path):
    base = _base()
    tuned = {name: tensor + 0.01 * torch.randn_like(tensor) for name, tensor in _body(base).items()}
    full, share = state(_onnx_file(tmp_path / "donor.onnx", _exported(tuned)), base)
    assert set(full) == set(base) and torch.equal(full["continue_head.0.bias"], base["continue_head.0.bias"])
    assert torch.allclose(full["encoder.square.weight"], tuned["encoder.square.weight"]) and share < 0.03


def _recipe(**over):
    table = {"out": "runs/x", "base": "smart-turn.onnx", "validate": "m/a",
             "ingredients": {"phone": {"checkpoint": "phone.onnx", "scale": [0.0, 0.2], "source": "https://example.org/phone"},
                             "calls": {"checkpoint": "c.pt"}}, **over}
    return parse_recipe(table, "x")


def test_recipe_takes_new_heads_from_our_own_run_never_from_an_outside_file():
    recipe = _recipe()
    assert [i.outside for i in recipe.ingredients] == [True, False]
    assert recipe.heads == {"continue_head": "calls", "floor_head": "calls"}  # not the first ingredient: it is outside
    with pytest.raises(ValueError, match="an outside model does not have this head"):
        _recipe(heads={"floor_head": "phone"})
    with pytest.raises(ValueError, match="no ingredient is one of our runs"):
        _recipe(ingredients={"phone": {"checkpoint": "phone.onnx"}})


def test_provenance_records_an_outside_file_by_hash_and_source(tmp_path):
    donor = _onnx_file(tmp_path / "phone.onnx", [np.ones((2, 3), np.float32)])
    run = tmp_path / "run"; run.mkdir()
    torch.save({}, run / "best.pt")
    (run / "config.json").write_text('{"manifests": "m/calls", "warm_start": "%s"}' % (tmp_path / "st.onnx"))
    recipe = _recipe(base=str(tmp_path / "st.onnx"), ingredients={"phone": {"checkpoint": str(donor), "source": "https://example.org/phone"},
                                                                  "calls": {"checkpoint": str(run / "best.pt")}})
    sources = provenance(recipe)
    assert sources["phone"]["outside"] and sources["phone"]["trained_on"] == "outside model https://example.org/phone"
    assert len(sources["phone"]["sha256"]) == 64 and sources["phone"]["same_base"] is None  # proven when its weights are loaded
    assert smart_turn_of(_recipe(base=str(run / "start.pt")), sources) == tmp_path / "st.onnx"  # the outside file has no say
