"""The v0.9.8 language stage: style-b replaces only the readout constants of v0.9.7, and every other output stays the same."""
import json

import numpy as np
import onnx
import pytest
from onnx import numpy_helper as nh

from model import style_build as sb

pytestmark = pytest.mark.skipif(not (sb.PARENT.exists() and sb.WEIGHTS.exists()), reason="the v0.9.7 file or style-b is not here")


def test_only_the_three_readout_constants_change(tmp_path):
    out = sb.build(tmp_path / "cuewise-full.onnx")
    old, new = (onnx.load(str(p)) for p in (sb.PARENT, out))
    before = {t.name: nh.to_array(t) for t in old.graph.initializer}
    after = {t.name: nh.to_array(t) for t in new.graph.initializer}
    changed = {name for name in before if not np.array_equal(before[name], after[name])}
    assert set(before) == set(after) and changed == set(sb.NAMES.values())
    assert [n.SerializeToString() for n in old.graph.node] == [n.SerializeToString() for n in new.graph.node]
    w = sb.readout()
    assert after["regional.weight"].shape == w["A"].shape == (3712, 106) and after["regional.order"].shape == (48, 4)


def test_a_different_parent_is_refused(tmp_path, monkeypatch):
    weights = dict(sb.shipped())
    weights["b"] = weights["b"] + 1.0
    monkeypatch.setattr(sb, "shipped", lambda: weights)
    with pytest.raises(ValueError, match="not the shipped readout"):
        sb.build(tmp_path / "x.onnx")


def test_the_recorded_check_passed():
    record = json.loads((sb.STAGE / "stage.json").read_text())
    check = record["check"]
    assert check["other_outputs_identical"] == check["inputs"] == 34 and check["language_vs_numpy"] < 1e-4
    assert record["build"]["weights"] == json.loads(sb.WEIGHTS.with_suffix(".json").read_text())["weights"]
