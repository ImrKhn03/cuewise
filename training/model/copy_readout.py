"""Build an experimental repeated-read graph from a Cuewise INT8 export.

The heads have separate hidden states. Copying continuation weights onto the
finish features would silently change their meaning. Reuse the original
continuation features, with a signed copy of their projection and a new bias.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh

from .integrity import sha


def edit(model, alpha):
    if not 0 < alpha <= 1:
        raise ValueError("expected 0 < alpha <= 1")
    graph = model.graph
    tensors = {t.name: t for t in graph.initializer}
    values = {k: nh.to_array(t) for k, t in tensors.items()
              if k.startswith(("model.continue_head.6.", "model.classifier.6.", "t_"))}
    if "copy.weight" in tensors:
        raise ValueError("readout already edited")

    def unique(op, key):
        node, = (n for n in graph.node if n.op_type == op and key in n.input)
        return node

    src = "model.continue_head.6.weight_Transposed_"
    bias = "model.classifier.6.bias"
    mm = unique("MatMulInteger", src + "quantized")
    mul = unique("Mul", src + "scale")
    dest = unique("Add", bias)
    w = values[src + "quantized"]
    if (w.dtype != np.int8 or w.shape != (64, 1) or np.any(w == -128)
            or np.any(values[src + "zero_point"] != 0) or mm.input[3] != src + "zero_point"
            or mul.input[1] != src + "scale" or dest.input[1] != bias
            or sum(bias in n.input for n in graph.node) != 1):
        raise ValueError("unsupported projection or shared bias")
    te, tc = (values[k].item() for k in ("t_end", "t_continue"))
    if not (0 < te < np.inf and 0 < tc < np.inf):
        raise ValueError("invalid temperatures")
    # logit = (W_e h_e + b_e - alpha * Te/Tc * (W_c h_c + b_c)) / Te
    factor = np.float32(alpha * te / tc)
    new_bias = values[bias] - factor * values["model.continue_head.6.bias"]
    tensors[bias].CopyFrom(nh.from_array(new_bias, bias))
    graph.initializer.extend([nh.from_array(-w, "copy.weight"),
                              nh.from_array(factor * values[src + "scale"], "copy.scale")])
    branch = [
        helper.make_node("MatMulInteger", [mm.input[0], "copy.weight", *mm.input[2:]], ["copy.int"]),
        helper.make_node("Cast", ["copy.int"], ["copy.float"], to=onnx.TensorProto.FLOAT),
        helper.make_node("Mul", [mul.input[0], "copy.scale"], ["copy.factor"]),
        helper.make_node("Mul", ["copy.float", "copy.factor"], ["copy.delta"]),
        helper.make_node("Add", [dest.input[0], "copy.delta"], ["copy.sum"]),
    ]
    index = next(i for i, n in enumerate(graph.node) if n == dest)
    dest.input[0] = "copy.sum"
    for node in reversed(branch):
        graph.node.insert(index, node)
    return {"alpha": alpha, "bias_before": values[bias].item(), "bias_after": new_bias.item(),
            "source_weights": w.size, "temperature_ratio": te / tc}


def build(source, output, alpha, threshold=None, slope=None):
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    model = onnx.load(source)
    report = edit(model, alpha)
    props = {p.key: p.value for p in model.metadata_props if not p.key.startswith("cuewise.one_read.")}
    props["cuewise.experimental"] = f"repeated reads only, continuation copy alpha={alpha}"
    if threshold is not None or slope is not None:
        if not (0 < threshold < 1 and 0 <= slope <= 100):
            raise ValueError("specify a valid threshold and slope together")
        props.update({"cuewise.end_of_turn_threshold": str(threshold), "cuewise.silence_slope": str(slope)})
    helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(model.SerializeToString())
    report.update(source=str(source), parent_sha256=sha(source), sha256=sha(output), metadata=props)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha", required=True, type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--slope", type=float)
    print(build(**vars(parser.parse_args())))
