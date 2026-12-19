"""The language readout: balanced fitting, and a graph that computes what the fit assumed."""
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper as h, TensorProto as T

build = pytest.importorskip("model.regional_build")
R = build.R
OLD = "ara ben dan deu eng fin fra hin ind ita jpn kor mar nld nor pol por rus spa tur ukr vie zho".split()


def stage_path():
    return build.STAGE if build.STAGE.exists() else R.WORK / "stage-language/cuewise-full.onnx"


def test_phone_languages_share_the_phone_weight_and_protected_rows_stay_out():
    kind = np.array(["long", "short", "anchor", "phone", "phone", "phone", "smart", "long"])
    origin = np.array(["calibrate", "calibrate", "anchors", "indic", "indic", "indic", "protect", "dev"])
    valid = np.array([False, False, False, False, False, True, True, True])
    y = np.array([4, 4, 7, 7, 7, 1, 4, 2])
    extra = np.array([1, 1, 1, 1])
    w = build.row_weights(kind, origin, valid, y, extra, .5, False)
    assert w[0] == 1. and w[1] == .9 and w[2] == 1.25
    assert w[5] == 0 and w[6] == 0 and w[7] == 0                       # development and protected rows
    assert w[3:5].sum() == pytest.approx(1.575) and w[8:].sum() == pytest.approx(1.575)   # two languages, equal shares
    with_dev = build.row_weights(kind, origin, valid, y, extra, .5, True)
    assert with_dev[6] == 0 and with_dev[7] == 1. and with_dev[5] > 0
    assert with_dev[[3, 4]].sum() == pytest.approx(2.075) and with_dev[[5, 8, 9, 10, 11]].sum() == pytest.approx(2.075)
    none = build.row_weights(kind[:3], origin[:3], valid[:3], y[:3], np.zeros(0, int), .5, False)
    assert none.tolist() == [1., .9, 1.25]


def test_closed_form_readout_separates_classes_and_weights_matter():
    rng = np.random.default_rng(5)
    centres = rng.normal(0, 1, (3, 12))
    y = rng.integers(0, 3, 600)
    x = (centres[y] + rng.normal(0, .4, (600, 12))).astype("f")
    a, b = R.project(build.moments(x, y, np.ones(600), 3), .05)
    assert ((x @ a + b).argmax(1) == y).mean() > .97
    w = np.where(y == 2, 0., 1.)                                         # a class with no weight is never fitted
    a, b = R.project(build.moments(x, y, w, 3), .05)
    assert ((x @ a + b).argmax(1) == 2).mean() < .05
    assert build.loss(np.array([[2., 0.], [0., 2.]]), np.array([0, 1]), 1.) < build.loss(
        np.array([[2., 0.], [0., 2.]]), np.array([0, 1]), 10.)


def toy(frames=7):
    """A graph with the tensors the readout reads, under their real names."""
    names = {"pool": ("/ReduceSum_output_0", [None, 384]), "hidden": ("/language/language.2/Mul_1_output_0", [None, 256]),
             "legacy": (build.LEGACY, [None, len(OLD)])}
    names.update({f"layer{i}": (name, [None, frames, 384]) for i, name in enumerate(build.LAYERS)})
    inputs = [h.make_tensor_value_info(k, T.FLOAT, ["batch", *shape[1:]]) for k, (_, shape) in names.items()]
    nodes = [h.make_node("Identity", [k], [name]) for k, (name, _) in names.items()]
    nodes.append(h.make_node("Softmax", [build.LEGACY], ["language"], axis=1))
    nodes.append(h.make_node("ReduceSum", ["pool"], ["other"], keepdims=0))
    outputs = [h.make_tensor_value_info("language", T.FLOAT, ["batch", len(OLD)]),
               h.make_tensor_value_info("other", T.FLOAT, [])]
    m = h.make_model(h.make_graph(nodes, "toy", inputs, outputs), opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    h.set_model_props(m, {"cuewise.languages": ",".join(OLD), "cuewise.window_seconds": "8"})
    return m, list(names)


@pytest.mark.parametrize("prior", [0., .3])
def test_graph_readout_matches_the_numpy_readout(prior):
    rng = np.random.default_rng(11)
    codes = (*OLD, "tam", "tel")
    width = sum(build.WIDTH.get(i, 384) for i in build.FEATURES)
    weights = dict(A=rng.normal(0, .05, (width, len(codes))).astype("f"), b=rng.normal(0, .1, len(codes)).astype("f"),
                   prior=np.float32(prior))
    m, keys = toy()
    before = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    build.attach(m, weights, codes, frames=7)
    after = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    feed = {k: rng.normal(0, 1, [3, *[d.dim_value for d in i.type.tensor_type.shape.dim][1:]]).astype("f")
            for k, i in zip(keys, m.graph.input)}
    language, other = after.run(None, feed)
    parts = []
    for i in build.FEATURES:
        tensor, stat = build.TENSORS[i]
        value = feed[keys[[n for n in ("/ReduceSum_output_0", "/language/language.2/Mul_1_output_0", build.LEGACY,
                                       *build.LAYERS)].index(tensor)]].astype("d")
        parts.append(value if stat is None else value.mean(1) if stat == "mean" else value.std(1))
    z = np.concatenate(parts, 1) @ weights["A"] + weights["b"]
    z[:, :len(OLD)] += prior * feed["legacy"]
    expected = np.exp(z - z.max(1, keepdims=True))
    expected /= expected.sum(1, keepdims=True)
    assert language.shape == (3, len(codes))
    np.testing.assert_allclose(language, expected, rtol=0, atol=2e-5)
    np.testing.assert_array_equal(other, before.run(["other"], feed)[0])     # nothing else moved
    props = {p.key: p.value for p in m.metadata_props}
    assert props["cuewise.languages"] == ",".join(codes) and props["cuewise.language_readout"] == "regional_v1"
    assert props["cuewise.window_seconds"] == "8"
    with pytest.raises(ValueError):
        build.attach(m, weights, codes, frames=7)                              # never twice


def test_readout_refuses_a_changed_language_order_or_shape():
    rng = np.random.default_rng(2)
    width = sum(build.WIDTH.get(i, 384) for i in build.FEATURES)
    good = dict(A=rng.normal(0, 1, (width, 24)).astype("f"), b=np.zeros(24, "f"), prior=np.float32(0))
    for codes, weights in [(("eng", *OLD[:22], "tam"), good), ((*OLD, "tam"), dict(good, A=good["A"][:-1])),
                           ((*OLD, "tam"), dict(good, b=np.full(24, np.nan, "f")))]:
        with pytest.raises(ValueError):
            build.attach(toy()[0], weights, codes, frames=7)


def test_multiple_recording_styles_vote_once_per_language():
    m, keys = toy()
    codes = (*OLD, "tam")
    order = np.tile(np.arange(len(codes), dtype=np.int64)[:, None], (1, 3))
    order[-1, 1], order[4, 2] = len(codes), len(codes)+1
    width = sum(build.WIDTH.get(i, 384) for i in build.FEATURES)
    weights = dict(A=np.zeros((width,len(codes)+2), "f"), b=np.zeros(len(codes)+2, "f"),
                   prior=np.float32(0), order=order)
    weights["b"][-2:] = [4., 2.]
    build.attach(m, weights, codes, frames=7)
    net = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    feed = {k: np.zeros([2,*[d.dim_value for d in i.type.tensor_type.shape.dim][1:]], "f")
            for k,i in zip(keys,m.graph.input)}
    result = net.run(["language"],feed)[0]
    assert result.shape == (2,len(codes))
    assert np.all(result.argmax(1) == len(codes)-1)
    np.testing.assert_allclose(result[:, -1] / result[:,4], np.exp(2.), rtol=1.e-5)
    bad = order.copy()
    bad[5, 1] = bad[4, 2]
    with pytest.raises(ValueError):
        build.attach(toy()[0], dict(weights,order=bad), codes, frames=7)


@pytest.mark.skipif(not ((build.STAGE.exists() or (R.WORK / "stage-language/cuewise-full.onnx").exists()) and R.BASE.exists()), reason="local frozen graphs required")
def test_real_graph_changes_only_the_language_vector():
    from cuewise import runtime
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    old, new = [ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"]) for p in (R.BASE, stage_path())]
    rng = np.random.default_rng(3)
    silence = runtime.features(np.zeros(0, "f"))
    for seconds in (1.5, 8.):
        x = runtime.features(rng.normal(0, .05, int(seconds * 16000)).astype("f"))
        feed = {"input_features": x, "agent_features": silence}
        a = dict(zip([o.name for o in old.get_outputs()], old.run(None, feed)))
        b = dict(zip([o.name for o in new.get_outputs()], new.run(None, feed)))
        assert list(a) == list(b) and b["language"].shape == (1, 48)
        assert abs(float(b["language"].sum()) - 1) < 1e-5
        for key in a:
            if key != "language":
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.skipif(not ((build.STAGE.exists() or (R.WORK / "stage-language/cuewise-full.onnx").exists()) and R.BASE.exists()), reason="local frozen graphs required")
def test_exact_speed_rewrites_keep_the_readout_and_every_other_output():
    import copy
    from cuewise import runtime
    from model import live_fast
    stage = onnx.load(stage_path())
    fast = live_fast.optimize(copy.deepcopy(stage), strided=True, skip=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    a, b = [ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"]) for m in (stage, fast)]
    rng = np.random.default_rng(9)
    silence = runtime.features(np.zeros(0, "f"))
    for seconds, agent in ((8., None), (2.5, None), (8., 8.)):
        feed = {"input_features": runtime.features(rng.normal(0, .08, int(seconds * 16000)).astype("f")),
                "agent_features": silence if agent is None else
                runtime.features(rng.normal(0, .08, int(agent * 16000)).astype("f"))}
        for name, old, new in zip([o.name for o in a.get_outputs()], a.run(None, feed), b.run(None, feed)):
            np.testing.assert_array_equal(old, new, err_msg=name)
