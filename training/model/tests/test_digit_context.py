"""Projection math, development boundaries and exported graph checks."""
import json
import numpy as np
import onnx
import pytest
from onnx import numpy_helper as nh
from model import digit_temporal as T, digit_export as E
from model.integrity import sha


def test_time_pooling_uses_only_requested_band():
    x = np.arange(60,dtype="f").reshape(2,30,1)
    blocks = T.blocks(x,10,26)
    np.testing.assert_allclose(blocks[0,:,0], [17.5,4,8.5,17.5,25.5])
    x[:,:4]=123456
    np.testing.assert_array_equal(T.blocks(x,10,26),blocks)


@pytest.mark.parametrize("shape",[(9,4),(4,9)])
def test_dual_and_primal_projection_match_weighted_least_squares(shape):
    rng = np.random.default_rng(867)
    x = rng.normal(size=shape)
    y = rng.normal(size=(shape[0],2))
    w = rng.uniform(.25,1.,shape[0])
    mass = w/w.sum()
    center = mass@x
    scale = np.sqrt(mass@(x-center)**2)
    z = (x-center)/scale
    for reg,a,b in T.solve(x,y,w):
        design = np.vstack([z*np.sqrt(mass[:,None]),np.eye(shape[1])*np.sqrt(reg)])
        targets = np.vstack([(y-mass@y)*np.sqrt(mass[:,None]),np.zeros((shape[1],2))])
        ref = np.linalg.lstsq(design,targets,rcond=None)[0]
        np.testing.assert_allclose(x@a+b,z@ref+mass@y,atol=2e-6)


def test_probe_partition_cannot_enter_capture_or_fit():
    with pytest.raises(ValueError):
        T.C.source("probe")
    with pytest.raises(ValueError):
        T.C.read("probe")


@pytest.mark.skipif(not E.MODEL.exists(),reason="requires local synthetic study")
def test_export_appends_only_new_nodes_and_constants():
    base = E.F.base().graph
    graph = onnx.load(E.MODEL).graph
    assert [o.name for o in graph.output[11:]]==["spoken_digit_score","masked_pcm"]
    for field in ("initializer","input","node","output"):
        a,b = getattr(base,field),getattr(graph,field)
        assert list(a)==list(b[:len(a)])
    params = {v.name:nh.to_array(v) for v in graph.initializer if v.name.startswith("context.")}
    spec,w,b = E.weights()
    np.testing.assert_array_equal(params["context.weight"][:,0],w)
    np.testing.assert_array_equal(params["context.bias"],b.reshape(1))
    assert params["context.threshold"]==np.float32(spec["threshold"])
    record = json.loads((T.ROOT/"build.json").read_text())
    assert record["graph"]==sha(E.MODEL)
    assert record["max_error"]<1.e-4
