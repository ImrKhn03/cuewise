"""Guard the first-stop search, split boundaries and single-graph export."""
import json
import numpy as np
import onnx
import pytest
from onnx import numpy_helper as nh

from model import paired_build as build
from model import wide_deadlines as d
from model.integrity import sha


def frame():
    rng = np.random.default_rng(912)
    group = np.repeat([0,1,3,4,5], [4,3,2,5,2])
    n = len(group)
    return d.I.T.Frame("device",rng.normal(size=(n,5)),group%2==1,group,7,
                       np.tile([500,800],n//2),rng.random(n)<.7,rng.random(n)<.2,
                       group>=3,rng.random(n)>.7,rng.random(n)>.2,rng.random(n)<.2,
                       np.repeat("route",n))


def test_first_stop_matrix_matches_chronological_counting():
    g = frame()
    rng = np.random.default_rng(912)
    a,b = [d.first(g,rng.normal(size=(6,n)),j) for j,n in enumerate((41,33))]
    np.testing.assert_array_equal(d.pair_counts(g,a,b),d.I.paired(g,a,b))
    none = np.full_like(a,len(g.y))
    np.testing.assert_array_equal(d.pair_counts(g,none,b),d.I.paired(g,none,b))
    assert not d.pair_counts(g,none,none).any()


def test_unique_decisions_keep_parent_and_drop_duplicate_columns():
    x = np.array([[2,2,2,4],[1,1,3,1]],dtype=np.int32)
    assert d.unique([x[:1],x[1:]]).tolist()==[0,2,3]
    assert d.unique([x[:,:2]]).tolist()==[0]


def test_training_filter_excludes_held_calls_and_rejects_other_sources():
    g = frame()
    w = np.ones((6,2))
    with pytest.raises(ValueError,match="training calls"):
        d.examples({g.name:g},w,0)
    g.name = d.I.T.ANCHORS[0]
    for j,ms in enumerate(d.TIMES):
        x,*_ = d.examples({g.name:g},w,j)
        ix = (g.ms==ms) & ~g.holdout & g.active & ~g.veto
        np.testing.assert_array_equal(x,g.x[ix])


@pytest.mark.skipif(not build.MODEL.exists(),reason="requires local paired model")
def test_graph_has_only_permitted_edits():
    before,after = [onnx.load(p).graph for p in (build.B.MODEL,build.MODEL)]
    assert len(after.output)==11
    for node,allowed in (
        (None,["regional.weight","regional.bias"]),
        ("echo.choose",["wave.linear","wave.absolute","wave.bias","wave.cross","acoustic.mix","acoustic.threshold"]),
        ("overlap.select",["overlap.scores.weight","overlap.scores.bias"]),
    ):
        a,b = [build.B.branch(g,node) if node else g for g in (before,after)]
        for key in allowed:
            old,new = [next(v for v in g.initializer if v.name==key) for g in (a,b)]
            x,y = map(nh.to_array,(old,new))
            assert x.shape==y.shape and np.isfinite(y).all()
            if node=="overlap.select":
                np.testing.assert_array_equal(x[...,:2],y[...,:2])
                for j in (2,3):
                    assert not np.array_equal(x[...,j],y[...,j])
            if node is None:
                np.testing.assert_array_equal(x[...,:82],y[...,:82])
            new.CopyFrom(old)
    assert before.SerializeToString()==after.SerializeToString()


@pytest.mark.skipif(not build.MODEL.exists(),reason="requires local paired model")
def test_saved_recipe_and_scorecards_agree():
    record = json.loads((build.OUT/"build.json").read_text())
    assert record["graph"]==sha(build.MODEL)
    assert record["parent"]==sha(build.B.MODEL)
    for path in (build.A.OUT,build.D.OUT,build.P.OUT):
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["weights"]==record["weights"][str(path)]==sha(path)
    for s in ("anchor","shipped","guarded"):
        scores = json.loads(build.A.OUT.with_suffix(".json").read_text())["checks"][s]
        assert scores["protected_lost"]==0
    for k,row in meta["counts"].items():
        before = meta["before"][k]
        assert row[0]>=before[0] and all(a<=b for a,b in zip(row[1:],before[1:]))

