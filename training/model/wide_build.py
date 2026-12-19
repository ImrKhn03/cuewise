"""Assemble the development-only Full graph from the locked parent and audited projections."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh

from . import wide_guard as G, wide_margin as M, style_build as S
from .integrity import sha

OUT = S.PARENT.parents[2] / "full-v098" / "development"
MODEL = OUT / "cuewise-full.onnx"
BASE = "678e3c6172ce425062851a45242202985ee360fed836ad918b6d58e4ee561f76"
CONFIG = dict(blend="mix", cut="threshold", slope="scale", low="minimum", high="maximum")


def fitted(path, **sources):
    record = json.loads(path.with_suffix(".json").read_text())
    for key, file in dict(weights=path, **sources).items():
        if sha(file) != record[key]:
            raise ValueError(f"stale {key} for {path}")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def branch(graph, name):
    node, = [n for n in graph.node if n.name == name]
    return next(a.g for a in node.attribute if a.name == "then_branch")


def replace(graph, name, before, after):
    tensor, = [t for t in graph.initializer if t.name == name]
    value = nh.to_array(tensor)
    if not np.array_equal(value, np.asarray(before, dtype=value.dtype)):
        raise ValueError("wrong parent value " + name)
    new = np.asarray(after, dtype=value.dtype)
    if not np.isfinite(new).all() or (new.shape != value.shape and name not in S.NAMES.values()):
        raise ValueError("invalid weight " + name)
    tensor.CopyFrom(nh.from_array(new, name))


def assemble():
    if sha(S.PARENT) != BASE:
        raise ValueError("wrong Full parent")
    graph = onnx.load(S.PARENT)
    old = S.shipped()
    new = fitted(G.PATH, code=G.__file__, style=S.WEIGHTS, parent=G.L.F.WEIGHTS,
                 recipe=G.A.__file__, plan=G.A.W.PLAN)
    if float(new["prior"]) or new["order"].shape[0] != 48:
        raise ValueError("unsupported language readout")
    for key, name in S.NAMES.items():
        replace(graph.graph, name, old[key], new[key])

    overlap = branch(graph.graph, "overlap.select")
    source = M.I.O.OUT / "live.npz"
    prev = M.I.L.read(source)
    live = fitted(M.OUTPUT, code=M.__file__, base=M.I.__file__, echo=M.ECHO,
                  plan=M.I.PLAN, parent=source)["w"]
    if prev.shape != live.shape or not np.array_equal(prev[:, 0], live[:, 0]):
        raise ValueError("unexpected change to the 500 ms projection")
    for key, row in (("weight", slice(None, -1)), ("bias", -1)):
        name = "overlap.scores." + key
        fixed = nh.to_array(next(t for t in overlap.initializer if t.name == name))[..., :2]
        replace(overlap, name, np.concatenate((fixed, prev[row]), -1),
                np.concatenate((fixed, live[row]), -1))

    acoustic = branch(graph.graph, "echo.choose")
    params, cfg = M.E.S.read()
    updated, settings = M.echo()
    for key in params:
        replace(acoustic, "wave." + key, params[key], updated[key])
    for key, suffix in CONFIG.items():
        replace(acoustic, "acoustic." + suffix, cfg[key], settings[key])
    meta = {p.key: p.value for p in graph.metadata_props}
    meta.update({"cuewise.experimental": "full-v0.9.8-development",
                 "cuewise.language_readout": "regional_style_v1"})
    onnx.helper.set_model_props(graph, meta)
    onnx.checker.check_model(graph, full_check=True)
    return graph


def publish(path: Path, content: bytes):
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(path)
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("xb") as f:
        f.write(content)
    temp.replace(path)


def build():
    model = assemble()
    OUT.mkdir(parents=True, exist_ok=True)
    publish(MODEL, model.SerializeToString())
    record = dict(parent=BASE, graph=sha(MODEL), builder=sha(__file__), language=sha(G.PATH),
                  intent=sha(M.OUTPUT), echo=sha(M.ECHO), outputs=[x.name for x in model.graph.output])
    publish(OUT / "build.json", json.dumps(record, indent=2).encode())
    print(MODEL, record)


if __name__ == "__main__":
    build()
