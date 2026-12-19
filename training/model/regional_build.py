"""Assemble and verify the frozen multilingual readout beside the original 23 codes."""
import argparse
import json

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from . import regional as R
from .integrity import sha
from .regional_fit import (CHOICE, CODES, FEATURES, FREEZE, RULE, SEALED, WEIGHTS, frozen,
                           loss, moments, row_weights, select)

STAGE = FREEZE / "cuewise-full.onnx"
MANIFEST = FREEZE / "stage.json"
LEGACY = "/language/language.6/Gemm_output_0"
LAYERS = ["/encoder/layer_norm/LayerNormalization_output_0"] + [f"/encoder/layers.{i}/Add_1_output_0" for i in range(4)]
# Feature index -> (graph tensor, statistic), in the order eval/language_dev.py writes them.
TENSORS = {1: ("/ReduceSum_output_0", None), 2: ("/language/language.2/Mul_1_output_0", None)}
for _i, _name in enumerate(LAYERS):
    TENSORS[3 + 2 * _i] = (_name, "mean")
    TENSORS[4 + 2 * _i] = (_name, "std")
WIDTH = {1: 384, 2: 256}


def attach(model, weights, codes=tuple(CODES), frames=None):
    """Add the readout beside the old head. The old soft-max stays in the file under another name.

    Time averages are one matrix product with a constant row: several times cheaper than ReduceMean here.
    """
    g = model.graph
    if np.asarray(weights["prior"]).shape != ():
        raise ValueError("expected a scalar prior")
    if frames is None:
        audio, = [i for i in g.input if i.name == "input_features"]
        frames = audio.type.tensor_type.shape.dim[2].dim_value // 2      # two input frames per encoder frame
    if frames < 1:
        raise ValueError("unknown number of encoder frames")
    a, b, prior = np.asarray(weights["A"], "f"), np.asarray(weights["b"], "f"), float(weights["prior"])
    old = next(p.value for p in model.metadata_props if p.key == "cuewise.languages").split(",")
    order = weights.get("order")
    n = len(codes)
    if order is not None:
        if (not isinstance(order, np.ndarray) or order.dtype != np.int64 or order.shape != (n,3)
                or not np.array_equal(order[:,0],np.arange(n)) or order.min()<0 or order.max()>=3*n):
            raise ValueError("invalid projection index")
        n = int(order.max())+1
        if len(np.unique(order)) != n or any(len(np.unique(np.where(order==j)[0]))!=1 for j in range(n)):
            raise ValueError("a column maps to multiple languages")
    if list(codes[:len(old)]) != old or a.shape != (sum(WIDTH.get(i, 384) for i in FEATURES), n) \
            or b.shape != (n,) or not (np.isfinite(a).all() and np.isfinite(b).all()) \
            or not np.isfinite(prior) or len(set(codes)) != len(codes) \
            or not all(len(code) == 3 and code.isascii() and code.isalpha() and code.islower() for code in codes):
        raise ValueError("the readout does not fit this graph")
    made = {o for n in g.node for o in n.output}
    if any(name.startswith("regional.") for name in made):
        raise ValueError("already attached")

    def op(kind, inputs, name, **attrs):
        g.node.append(h.make_node(kind, inputs, ["regional." + name], name="regional." + name, **attrs))
        return "regional." + name

    def const(name, value):
        g.initializer.append(nh.from_array(np.asarray(value), "regional." + name))
        return "regional." + name

    means, pieces = {}, []
    average = const("average", np.full((1, frames), 1. / frames, "f"))
    for i in FEATURES:
        tensor, stat = TENSORS[i]
        if tensor not in made:
            raise ValueError("the base graph lacks " + tensor)
        if stat is None:
            pieces.append(op("Flatten", [tensor], f"x{i}", axis=1))
            continue
        if tensor not in means:
            means[tensor] = op("MatMul", [average, tensor], f"mean.{len(means)}")       # [batch, 1, width]
        if stat == "mean":
            pieces.append(op("Flatten", [means[tensor]], f"x{i}", axis=1))
        else:
            centred = op("Sub", [tensor, means[tensor]], f"x{i}.centred")
            variance = op("MatMul", [average, op("Mul", [centred, centred], f"x{i}.square")], f"x{i}.variance")
            pieces.append(op("Flatten", [op("Sqrt", [variance], f"x{i}.spread")], f"x{i}", axis=1))
    z = op("Add", [op("MatMul", [op("Concat", pieces, "features", axis=1), const("weight", a)], "projection"),
                   const("bias", b)], "scores")
    if order is not None:
        views = op("Gather", [z, const("order",order)], "views", axis=1)
        z = op("ReduceMax", [views], "per_language", axes=[2], keepdims=0)
    if prior:
        share = prior * np.eye(len(old), len(codes), dtype="f")
        z = op("Add", [z, op("MatMul", [LEGACY, const("legacy", share)], "legacy.part")], "mixed")
    head, = [n for n in g.node if "language" in n.output]
    if head.op_type != "Softmax" or list(head.input) != [LEGACY]:
        raise ValueError("changed language head")
    head.output[0] = "regional.previous"
    g.node.append(h.make_node("Softmax", [z], ["language"], name="regional.language", axis=1))
    out, = [o for o in g.output if o.name == "language"]
    out.CopyFrom(h.make_tensor_value_info("language", T.FLOAT, ["batch", len(codes)]))
    props = {p.key: p.value for p in model.metadata_props}
    props.update({"cuewise.languages": ",".join(codes), "cuewise.language_readout": "regional_v1"})
    h.set_model_props(model, props)
    onnx.checker.check_model(model, full_check=True)


def assembled(weights):
    m = onnx.load(R.BASE, load_external_data=False)
    original = [t.SerializeToString() for t in m.graph.initializer]
    attach(m, weights)
    if original != [t.SerializeToString() for t in m.graph.initializer[:len(original)]]:
        raise ValueError("changed source weights")
    return m


def verified():
    choice, weights = frozen()
    expected = json.loads(MANIFEST.read_text())
    if (expected.get("model") != sha(STAGE) or expected.get("choice") != sha(CHOICE)
            or expected.get("builder") != sha(__file__) or expected.get("parent") != sha(R.BASE)):
        raise ValueError("the language graph or its provenance changed")
    # Rebuild in memory, including the prior, normalization and label order.
    if assembled(weights).SerializeToString() != STAGE.read_bytes():
        raise ValueError("staged graph differs from the recorded build")
    return choice


def build():
    _, weights = frozen()
    m = assembled(weights)
    STAGE.parent.mkdir(exist_ok=True)
    with STAGE.open("xb") as f:
        f.write(m.SerializeToString())
    record = dict(model=sha(STAGE), bytes=STAGE.stat().st_size, parent=sha(R.BASE),
                  choice=sha(CHOICE), builder=sha(__file__), weights=sha(WEIGHTS))
    with MANIFEST.open("x") as f:
        json.dump(record, f, indent=2)
    verified()
    print(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("select", "build"))
    {"select": select, "build": build}[p.parse_args().task]()
