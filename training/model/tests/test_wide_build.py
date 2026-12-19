"""Protect the scope of the three development edits, including nested ONNX branches."""
import numpy as np
import onnx
import pytest
from onnx import numpy_helper as nh

from model import wide_build as B


def test_rejects_bad_constants():
    g = onnx.GraphProto()
    g.initializer.append(nh.from_array(np.ones(2, "f"), "x"))
    with pytest.raises(ValueError, match="wrong parent"):
        B.replace(g, "x", [1, 2], [3, 4])
    for bad in ([np.inf, 1], [1], [np.nan, 1]):
        with pytest.raises(ValueError, match="invalid weight"):
            B.replace(g, "x", [1, 1], bad)


@pytest.mark.skipif(not (B.MODEL.exists() and B.S.PARENT.exists()), reason="requires local Full artifacts")
def test_development_edits_only_change_intended_constants():
    old, new = [onnx.load(p).graph for p in (B.S.PARENT, B.MODEL)]
    assert len(old.output) == len(new.output) == 11
    for selector, allowed in (
        (None, set(B.S.NAMES.values())),
        ("overlap.select", {"overlap.scores.weight", "overlap.scores.bias"}),
        ("echo.choose", {"wave.linear", "wave.absolute", "wave.bias", "wave.cross", "acoustic.threshold"}),
    ):
        a, b = [(B.branch(g, selector) if selector else g) for g in (old, new)]
        for name in allowed:
            prev, curr = [next(t for t in g.initializer if t.name == name) for g in (a, b)]
            x, y = map(nh.to_array, (prev, curr))
            assert not np.array_equal(x, y), name
            if selector == "overlap.select":
                np.testing.assert_array_equal(x[..., :3], y[..., :3])
            if not selector:
                np.testing.assert_array_equal(x, y[..., :x.shape[-1]])
            curr.CopyFrom(prev)
    assert old.SerializeToString() == new.SerializeToString()
