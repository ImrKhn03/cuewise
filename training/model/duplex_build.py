"""Fold two fitted logit corrections into one frozen ten-output ONNX model."""
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
from cuewise import Cuewise
from .duplex_features import SOURCE, WORK, EMBED, FLOOR, compute, extractor, read, datasets
from .duplex_fit import design, base
from .integrity import sha

DEST = WORK / "cuewise-full.onnx"


def attach(model, weights, bias):
    if weights.shape != (166, 2) or bias.shape != (2,) or not np.isfinite(weights).all() or not np.isfinite(bias).all():
        raise ValueError("invalid duplex correction")
    g = model.graph
    nodes = {o: n for n in g.node for o in n.output}
    outputs = ("short.previous.echo", "echo", "/Softmax_1_output_0", "barge_in", "backchannel")
    if [nodes[name].op_type for name in outputs] != ["Sigmoid", "Max", "Softmax", "Gather", "Gather"]:
        raise ValueError("unexpected source heads")
    if any(k not in nodes for k in EMBED):
        raise ValueError("source features missing")
    for k in outputs:
        g.node.remove(nodes[k])

    def const(key, data, dtype=np.float32):
        key = "duplex." + key
        g.initializer.append(nh.from_array(np.asarray(data, dtype=dtype), key))
        return key

    def op(kind, key, *args, **attrs):
        key = "duplex." + key
        g.node.append(h.make_node(kind, list(args), [key], **attrs))
        return key

    room, floor, logits, raw, match, tail, direct = EMBED
    axis = const("axis", [1], np.int64)
    raw2 = op("Unsqueeze", "raw", raw, axis)
    first = op("ReduceMax", "match", match, axes=[1], keepdims=1)
    last = op("ReduceMax", "tail", tail, axes=[1], keepdims=1)
    inputs = op("Concat", "features", room, floor, raw2, logits, first, last, axis=1)
    z = op("MatMul", "z", inputs, const("weight", weights))
    correction = op("Add", "delta", z, const("bias", bias))
    echo = op("Gather", "echo", correction, const("zero", 0, np.int64), axis=1)
    barge = op("Gather", "barge", correction, const("one", [1], np.int64), axis=1)
    nodes["short.previous.echo"].input[0] = op("Add", "echo_logit", raw, echo)
    delta = op("Mul", "barge_delta", barge, const("axis_mask", [[0., 1., 0.]]))
    nodes["/Softmax_1_output_0"].input[0] = op("Add", "floor_logits", logits, delta)
    g.node.extend(nodes[k] for k in outputs)
    props = {v.key: v.value for v in model.metadata_props}
    props["cuewise.experimental"] = "full-v0.9.2"
    h.set_model_props(model, props)
    onnx.checker.check_model(model, full_check=True)


def main():
    selection = json.loads((WORK / "selection.json").read_text())
    path = WORK / "correction.npz"
    if sha(SOURCE) != selection["parent_sha256"] or sha(path) != selection["weights"]:
        raise ValueError("changed graph or weights")
    before = onnx.load(SOURCE)
    with np.load(path, allow_pickle=False) as f:
        w, b = f["weights"], f["bias"]
    attach(before, w, b)
    original = onnx.load(SOURCE)
    if (list(before.graph.output) != list(original.graph.output)
            or list(before.graph.input) != list(original.graph.input)
            or list(before.graph.initializer[:len(original.graph.initializer)]) != list(original.graph.initializer)):
        raise ValueError("source parameters or interface changed")
    if DEST.exists():
        raise FileExistsError(DEST)
    staging = WORK / "verify.onnx"
    staging.write_bytes(before.SerializeToString())
    old, new = [Cuewise.load(p, threads=2) for p in (SOURCE, staging)]
    if old.policy != new.policy or new.policy.barge_in_threshold != .5 or len(new.languages) != 23:
        raise ValueError("incorrect runtime defaults")
    from .full_skills import clips
    errors, count = [], 0
    for name, rows in datasets("val").items():
        d = read(name, "val", rows)
        correction = design(d) @ w + b
        echo = np.maximum(1 / (1 + np.exp(-base(d, True) - correction[:, 0])), d["direct"][:, 0])
        barge = 1 / (1 + np.exp(-base(d, False) - correction[:, 1]))
        for i, (mic, ref, _) in enumerate(clips(name, rows[:8])):
            a, c = [m.predict(mic, agent_audio=ref, agent_speaking=True) for m in (old, new)]
            errors.extend([abs(c.echo - echo[i]), abs(c.barge_in - barge[i])])
            for k in ("end_of_turn","will_continue","language","language_probability","phone_line",
                      "noise","speaking_rate","sentence_complete"):
                if getattr(a,k) != getattr(c,k):
                    raise ValueError(f"unexpected {k} drift")
            count += 1
    if max(errors) > 2e-5:
        raise ValueError(f"export mismatch {max(errors)}")
    staging.rename(DEST)
    report = dict(sha256=sha(DEST), parent=sha(SOURCE), source=sha(__file__), bytes=DEST.stat().st_size,
                  selected=sha(WORK / "selection.json"), weights=sha(path), compared=count,
                  max_error=float(max(errors)), outputs=[o.name for o in before.graph.output],
                  defaults=vars(new.policy))
    with (WORK / "package.json").open("x") as file:
        json.dump(report,file,indent=2)
    print(report)


if __name__ == "__main__":
    main()
