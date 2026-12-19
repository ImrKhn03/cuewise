import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eval"))
from fold_activity import merge


def test_fold_strictly_preserves_echo_column_and_matches_residual():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(128,166))
    w = rng.normal(size=(166,2))
    b = rng.normal(size=2)
    extra = rng.normal(size=(173,1))
    extra[166:] = 0
    shift = np.array(.1)
    merged, bias = merge(w,b,extra,shift)
    np.testing.assert_array_equal(w[:,0],merged[:,0])
    assert b[0] == bias[0]
    expected = (x@w+b)[:,1] + (x@extra[:166])[:,0] + shift
    np.testing.assert_allclose((x@merged+bias)[:,1],expected,atol=1e-10)
    for value in (1., np.nan):
        extra[-1] = value
        with pytest.raises(ValueError):
            merge(w,b,extra,shift)
