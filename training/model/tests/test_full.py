from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from model.full_fit import compatible_floor, logit
from model.full_build import update_floor, update_channels
from model.full_skills import spectrum
from model.channel_fit import fit
from model.network import head


def test_weight_transfer_requires_identical_non_floor_parameters():
    a = {"encoder.w": torch.tensor([1.]), "floor_head.0.weight": torch.tensor([3.])}
    b = {"encoder.w": torch.tensor([1.]), "floor_head.0.weight": torch.tensor([5.])}
    assert compatible_floor(a, b, .75)["0.weight"].item() == 4.5
    assert a["floor_head.0.weight"].item() == 3.
    for bad in ({**b, "encoder.w": torch.tensor([2.])},
                {**b, "floor_head.0.weight": torch.ones(2)},
                {**b, "floor_head.0.weight": torch.tensor([float("nan")])}):
        with pytest.raises(ValueError):
            compatible_floor(a, bad, .5)


def test_channel_weights_fold_center_and_scale():
    x = np.array([[-1., 1.], [0., 1.], [2., 1.], [3., 1.]])
    y = np.array([[0., 1.], [0., 1.], [1., 0.], [1., 0.]])
    w, b = fit(x, y)
    np.testing.assert_array_equal(x @ w + b > 0, y)
    assert np.isfinite(logit(np.array([0., 1.]))).all()


def test_spectral_head_matches_onnx_with_dynamic_batches():
    import onnxruntime as ort
    from onnx import helper as h
    x = h.make_tensor_value_info("input_features", onnx.TensorProto.FLOAT, ["n", 80, 800])
    outputs = [h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, ["n"]) for name in ("noise", "phone_line")]
    nodes = [h.make_node("ReduceMean", ["input_features"], ["base"], axes=[1, 2], keepdims=0)]
    nodes.extend(h.make_node("Sigmoid", ["base"], [o.name]) for o in outputs)
    model = h.make_model(h.make_graph(nodes, "test", [x], outputs), opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    rng = np.random.default_rng(7)
    w = rng.normal(0, .02, (320, 2)).astype("f")
    b = np.array([.3, -.3], dtype="f")
    update_channels(model, w, b, {"noise": .75, "phone_line": 1.})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    for batch in (1, 3):
        audio = rng.normal(size=(batch, 80, 800)).astype("f")
        noise, phone = session.run(None, {"input_features": audio})
        expected = spectrum(audio) @ w + b
        expected[:, 1] = expected[:, 1] * .75 + audio.mean(axis=(1, 2)) * .25
        np.testing.assert_allclose(np.column_stack([phone, noise]), 1 / (1 + np.exp(-expected)), atol=1e-6)


def test_export_preserves_all_outputs_and_turn_weights():
    from model.full_records import GRAPH, OUT
    candidate = OUT / "cuewise-full-v09.int8.onnx"
    if not GRAPH.exists() or not candidate.exists():
        pytest.skip("local Full exports unavailable")
    a, b = [onnx.load(p) for p in (GRAPH, candidate)]
    assert len(a.graph.output) == 10 and list(a.graph.output) == list(b.graph.output)
    assert list(a.graph.input) == list(b.graph.input)
    tensors = {v.name: v for v in b.graph.initializer}
    for v in a.graph.initializer:
        if not v.name.startswith("model.floor_head."):
            assert tensors[v.name] == v
    update_floor(a, head(384, 3).state_dict())
    onnx.checker.check_model(a)


def test_direct_echo_requires_matching_current_audio_and_handles_silence():
    from model.short_build import extend
    import onnxruntime as ort
    from onnx import helper as h

    args = [h.make_tensor_value_info(k, onnx.TensorProto.FLOAT, ["n", 80, 800])
            for k in ("input_features", "agent_features")]
    outputs = [h.make_tensor_value_info(k, onnx.TensorProto.FLOAT, ["n"]) for k in ("echo", "noise")]
    nodes = [
        h.make_node("ReduceMean", ["input_features"], ["channel.noise.old"], axes=[1, 2], keepdims=0),
        h.make_node("ReduceMean", ["input_features"], ["bands"], axes=[2], keepdims=0),
        h.make_node("Concat", ["bands"] * 4, ["channel.stats"], axis=1),
        h.make_node("Sigmoid", ["channel.noise.old"], ["noise"]),
        h.make_node("Sigmoid", ["channel.noise.old"], ["echo"]),
    ]
    graph = h.make_model(h.make_graph(nodes, "test", args, outputs), opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    extend(graph, np.zeros(320, np.float32), 4.)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1201)
    ref = rng.uniform(-.6, .6, (5, 80, 800)).astype("f")
    ref[0] = 0
    mic = np.roll(ref, 17, axis=2)
    mic[1] -= .3  # global level shift in log mel space
    mic[2, :, -10:] = rng.uniform(-.6, .6, (80, 10))
    mic[3] = rng.uniform(-.6, .6, (80, 800))
    mic[4, :, :40] = 0
    echo, noise = session.run(None, {"input_features": mic, "agent_features": ref})
    assert (echo == 1).tolist() == [False, True, False, False, True]
    assert (noise > .9).tolist() == [True, False, False, False, True]


def test_final_full_preserves_unrelated_weights_and_output_signature():
    from model.short_build import SOURCE, DEST
    if not DEST.exists() or not SOURCE.exists():
        pytest.skip("local Full exports unavailable")
    a, b = [onnx.load(p) for p in (SOURCE, DEST)]
    assert list(a.graph.input) == list(b.graph.input)
    assert list(a.graph.output) == list(b.graph.output)
    assert list(a.graph.initializer) == list(b.graph.initializer[:len(a.graph.initializer)])
    for old, new in zip(a.graph.node, b.graph.node):
        if old.output[0] in {"echo", "noise"}:
            assert new.output[0] == "short.previous." + old.output[0]
            old.output[0] = new.output[0]
        assert old == new
