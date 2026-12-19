"""Build one eight-second, ten-output Full candidate without altering the original."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh
import torch

from .full_fit import compatible_floor, DONORS
from .full_records import GRAPH, OUT, PARENTS
from .integrity import sha

CANDIDATE = OUT / "cuewise-full-v09.int8.onnx"


def update_floor(model, state):
    tensors = {v.name: v for v in model.graph.initializer}

    def put(name, value):
        old = nh.to_array(tensors[name])
        if old.shape != value.shape or old.dtype != value.dtype or not np.isfinite(value).all():
            raise ValueError(f"incompatible tensor {name}")
        tensors[name].CopyFrom(nh.from_array(np.ascontiguousarray(value), name))

    for key, value in state.items():
        name = "model.floor_head." + key
        w = value.numpy()
        if w.ndim == 1:
            put(name, w)
        else:
            scale = np.maximum(np.abs(w).max(1), 1e-8) / 127.
            quantized = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
            put(name + "_Transposed_quantized", quantized.T)
            put(name + "_Transposed_scale", scale)
            put(name + "_Transposed_zero_point", np.zeros(len(w), np.int8))


def update_channels(model, w, b, settings):
    graph = model.graph

    def const(key, value):
        graph.initializer.append(nh.from_array(np.asarray(value), key))
        return key

    def op(kind, name, *inputs, **attrs):
        name = "channel." + name
        graph.node.append(helper.make_node(kind, list(inputs), [name], **attrs))
        return name

    x = "input_features"
    mean = op("ReduceMean", "mean", x, axes=[2], keepdims=0)
    axes = const("channel.axes", np.array([2], dtype=np.int64))
    centered = op("Sub", "centered", x, op("Unsqueeze", "center", mean, axes))
    var = op("ReduceMean", "var", op("Mul", "square", centered, centered), axes=[2], keepdims=0)
    std = op("Sqrt", "std", var)
    high = op("ReduceMax", "hi", x, axes=[2], keepdims=0)
    low = op("ReduceMin", "lo", x, axes=[2], keepdims=0)
    features = op("Concat", "stats", mean, std, high, low, axis=1)
    for i, name in enumerate(("phone_line", "noise")):
        a = settings[name]
        if not 0 <= a <= 1:
            raise ValueError("invalid blend")
        original, = [node for node in graph.node if list(node.output) == [name]]
        if original.op_type != "Sigmoid":
            raise ValueError("expected a binary head")
        logit = original.input[0]
        graph.node.remove(original)
        extra = op("MatMul", name + ".extra", features, const(name + ".W", w[:, i] * np.float32(a)))
        offset = op("Add", name + ".offset", extra, const(name + ".b", np.float32(b[i] * a)))
        scaled = op("Mul", name + ".old", logit, const(name + ".mix", np.float32(1 - a)))
        blended = op("Add", name + ".blend", scaled, offset)
        graph.node.append(helper.make_node("Sigmoid", [blended], [name]))


def main():
    selection = json.loads((OUT / "selection.json").read_text())
    selected = selection["selected"]
    if selected["turn"] != "parent":
        raise ValueError("this export requires the original turn head")
    name, alpha = selected["floor"].split("@")
    if name not in DONORS:
        raise ValueError("unknown donor")
    paths = {"parent": GRAPH, "checkpoint": PARENTS["full"], name: Path("runs") / name / "best.pt",
             "channels": OUT / "channels.npz"}
    for key, path in paths.items():
        if sha(path) != selection["sha256"][key]:
            raise ValueError(f"changed input {path}")
    parent, donor = [torch.load(paths[k], map_location="cpu", weights_only=True) for k in ("checkpoint", name)]
    state = compatible_floor(parent, donor, float(alpha))
    model = onnx.load(GRAPH)
    before = {x.name: x.SerializeToString() for x in model.graph.initializer}
    update_floor(model, state)
    with np.load(paths["channels"]) as z:
        update_channels(model, z["w"], z["b"], selected)
    changed = [x.name for x in model.graph.initializer if x.name in before and x.SerializeToString() != before[x.name]]
    if not changed or any(not k.startswith("model.floor_head.") for k in changed):
        raise ValueError("unexpected changed tensors")
    props = {p.key: p.value for p in model.metadata_props}
    rule = json.loads((OUT / "policy.json").read_text())["rule"]
    props.update({"cuewise.end_of_turn_threshold": str(rule["threshold"]),
                  "cuewise.silence_slope": str(rule["slope"]), "cuewise.experimental": "full-v09"})
    helper.set_model_props(model, props)
    onnx.checker.check_model(model, full_check=True)
    with CANDIDATE.open("xb") as f:
        f.write(model.SerializeToString())
    report = dict(sha256=sha(CANDIDATE), bytes=CANDIDATE.stat().st_size, graph_metadata=props,
                  changed=changed, selected=selected, recommended_barge_threshold=.5,
                  outputs=[x.name for x in model.graph.output])
    (OUT / "build.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
