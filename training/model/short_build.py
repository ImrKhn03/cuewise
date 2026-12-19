"""Extend Full in place in memory. Keep the earlier file for paired evaluation."""
import argparse
import json

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from .integrity import sha
from .short_noise import WORK, OUT

SOURCE = OUT / "candidate/cuewise-full.onnx"
DEST = OUT / "voice/cuewise-full.onnx"
BARGE = .5


def extend(model, weights, bias, *, pilot=False):
    g = model.graph

    def const(name, data, dtype=np.float32):
        name = "short." + name
        g.initializer.append(nh.from_array(np.asarray(data, dtype=dtype), name))
        return name

    def op(kind, name, *inputs, **attrs):
        name = "short." + name
        g.node.append(h.make_node(kind, list(inputs), [name], **attrs))
        return name

    def original(name):
        node, = [node for node in g.node if list(node.output) == [name]]
        if node.op_type != "Sigmoid" or any(name in n.input for n in g.node):
            raise ValueError("expected a terminal sigmoid")
        node.output[0] = "short.previous." + name
        return node.output[0]

    if weights.shape != (320,) or not np.isfinite(weights).all() or not np.isfinite(bias):
        raise ValueError("invalid noise weights")
    old_noise, old_echo = original("noise"), original("echo")
    # Left padding gives identical spectra in the first frames. Use the long-window
    # projection everywhere else. The original neural logit also sees both lengths.
    prefix = op("Gather", "first", "input_features", const("start", np.arange(10), np.int64), axis=2)
    diff = op("Sub", "delta", op("ReduceMax", "hi", prefix, axes=[2], keepdims=0),
              op("ReduceMin", "lo", prefix, axes=[2], keepdims=0))
    padded = op("Less", "padded", op("ReduceMax", "span", diff, axes=[1], keepdims=0), const("tol", 1e-5))
    linear = op("MatMul", "projection", "channel.stats", const("noise.W", weights * .75))
    offset = op("Add", "offset", linear, const("noise.b", float(bias) * .75))
    logit = op("Add", "logit", "channel.noise.old", offset)
    new_noise = op("Sigmoid", "noise", logit)
    g.node.append(h.make_node("Where", [padded, new_noise, old_noise], ["noise"]))

    # Direct digital feedback can be much cleaner than a room echo. Look for an
    # almost exact spectral copy at a single delay, including the most recent 100 ms.
    # Keep the learned echo detector on everything else, including quiet references.
    scale = const("scale", np.log(100.))

    def amplitude(x, name, frames):
        x = op("Gather", name, x, const(name + ".idx", np.arange(800 - frames, 800), np.int64), axis=2)
        peak = op("ReduceMax", name + ".peak", x, axes=[1, 2])
        rel = op("Sub", name + ".relative", x, peak)
        amp = op("Exp", name + ".amp", op("Mul", name + ".power", rel, scale))
        return op("Sub", name + ".clean", amp, op("ReduceMin", name + ".floor", amp, axes=[1, 2]))

    mic = amplitude("input_features", "mic", 60)
    ref = amplitude("agent_features", "ref", 100)
    caller = op("Unsqueeze", "expand", mic, const("axis", [2], np.int64))
    indices = np.arange(41)[:, None] + np.arange(60)
    agent = op("Gather", "delays", ref, const("lags", indices, np.int64), axis=2)
    bands = const("bands", [1], np.int64)
    frames = const("frames", [2], np.int64)
    tail = const("tail", np.arange(50, 60), np.int64)
    epsilon = const("eps", 1e-5)

    def sums(name, x, y):
        a = op("ReduceSum", name + ".bands", op("Mul", name + ".mul", x, y), bands, keepdims=0)
        last = op("Gather", name + ".tail", a, tail, axis=2)
        return [op("ReduceSum", name + k, value, frames, keepdims=0) for k, value in ((".all", a), (".now", last))]

    tests = []
    cutoffs = (.98, .95) if pilot else (.9975, .99)
    for i, (dot, xx, yy) in enumerate(zip(sums("xy", caller, agent), sums("xx", caller, caller),
                                          sums("yy", agent, agent))):
        name = "cos" + str(i)
        power = op("Mul", name + ".product", xx, yy)
        denom = op("Sqrt", name + ".denom", op("Add", name + ".safe", power, epsilon))
        similarity = op("Div", name, dot, denom)
        tests.append(op("Greater", name + ".ok", similarity, const(name + ".threshold", cutoffs[i])))
    matched = op("And", "both", *tests)
    score = op("Cast", "match", matched, to=onnx.TensorProto.FLOAT)
    any_match = op("ReduceMax", "direct", score, axes=[1], keepdims=0)
    g.node.append(h.make_node("Max", [old_echo, any_match], ["echo"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="reproduce the first, more permissive guard")
    pilot = parser.parse_args().pilot
    destination = (WORK / DEST.name) if pilot else DEST
    destination.parent.mkdir(exist_ok=True)
    archive = WORK / "short.npz"
    metadata = json.loads(archive.with_suffix(".json").read_text())
    if sha(SOURCE) != json.loads((OUT / "package.json").read_text())["sha256"] or sha(archive) != metadata["sha256"]:
        raise ValueError("unexpected input")
    model = onnx.load(SOURCE)
    with np.load(archive) as z:
        extend(model, z["w"], z["b"].item(), pilot=pilot)
    props = {p.key: p.value for p in model.metadata_props}
    props.update({"cuewise.experimental": "full-v09.1" if pilot else "full-v0.9.1",
                  "cuewise.recommended_barge_in_threshold": str(.425 if pilot else BARGE)})
    h.set_model_props(model, props)
    onnx.checker.check_model(model, full_check=True)
    with destination.open("xb") as f:
        f.write(model.SerializeToString())
    report = dict(sha256=sha(destination), bytes=destination.stat().st_size, onnx=str(destination), parent_sha256=sha(SOURCE),
                  build_code=sha(__file__), metadata=props, training=metadata)
    (destination.parent / "package.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
