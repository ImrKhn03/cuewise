"""Keep the established floor decision when under three seconds of context are available."""
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from cuewise import Cuewise
from .duplex_build import WORK, DEST, SOURCE
from .duplex_features import datasets, FLOOR
from .integrity import sha

FINAL = WORK / "client/cuewise-full.onnx"


def guard_floor(graph):
    g = graph.graph
    node, = [n for n in g.node if list(n.output) == ["duplex.barge_delta"]]
    if list(node.input)[0] != "duplex.barge":
        raise ValueError("unexpected duplex branch")
    idx = next(i for i,n in enumerate(g.node) if list(n.output) == ["duplex.barge_delta"])
    def const(name, arr, kind):
        g.initializer.append(nh.from_array(np.asarray(arr, dtype=kind), name))
        return name
    # The first five seconds are flat for an input padded to eight seconds.
    # Exclude the two boundary frames touched by the centered STFT.
    start = const("history.start", [0], np.int64)
    end = const("history.end", [498], np.int64)
    axis = const("history.axis", [2], np.int64)
    tol = const("history.tol", 1e-5, np.float32)
    zero = const("history.zero", 0., np.float32)
    nodes = [
        h.make_node("Slice", ["input_features",start,end,axis], ["history.prefix"]),
        h.make_node("ReduceMax", ["history.prefix"], ["history.max"], axes=[2], keepdims=0),
        h.make_node("ReduceMin", ["history.prefix"], ["history.min"], axes=[2], keepdims=0),
        h.make_node("Sub", ["history.max","history.min"], ["history.range"]),
        h.make_node("ReduceMax", ["history.range"], ["history.span"], axes=[1], keepdims=1),
        h.make_node("Less", ["history.span",tol], ["history.flat"]),
        h.make_node("ReduceMax", ["agent_features"], ["history.ref_max"], axes=[1,2], keepdims=0),
        h.make_node("ReduceMin", ["agent_features"], ["history.ref_min"], axes=[1,2], keepdims=0),
        h.make_node("Sub", ["history.ref_max","history.ref_min"], ["history.ref_span"]),
        h.make_node("Less", ["history.ref_span",tol], ["history.silent"]),
        h.make_node("Unsqueeze", ["history.silent",const("history.column",[1],np.int64)], ["history.absent"]),
        h.make_node("Or", ["history.flat","history.absent"], ["history.skip"]),
        h.make_node("Where", ["history.skip",zero,"duplex.barge"], ["history.barge"]),
    ]
    node.input[0] = "history.barge"
    for i,n in enumerate(nodes):
        g.node.insert(idx + i,n)
    props = {p.key:p.value for p in graph.metadata_props}
    props["cuewise.floor_correction_min_context_s"] = "3"
    props["cuewise.floor_correction_requires_playback"] = "true"
    h.set_model_props(graph,props)
    onnx.checker.check_model(graph,full_check=True)


def main():
    if FINAL.exists() or sha(DEST) != json.loads((WORK / "package.json").read_text())["sha256"]:
        raise ValueError("unexpected input or existing output")
    train = datasets("train")
    min_history = min(r["audio_end"] for n in FLOOR for r in train[n])
    if min_history < 3.:
        raise ValueError("recheck training history")
    graph = onnx.load(DEST)
    guard_floor(graph)
    FINAL.parent.mkdir(exist_ok=True)
    trial = FINAL.parent / "check.onnx"
    trial.write_bytes(graph.SerializeToString())
    parent, before, after = [Cuewise.load(p, threads=1) for p in (SOURCE, DEST, trial)]
    rng = np.random.default_rng(8)
    for seconds in (.8, 2., 3., 4., 8.):
        x, ref = rng.normal(0., .03,(2,int(seconds * 16000))).astype(np.float32)
        if seconds == 8:
            x[:16000] = 0
        a, b, c = [m.predict(x, agent_audio=ref,agent_speaking=True) for m in (parent,before,after)]
        expected = a if seconds <= 3 else b
        for k in ("barge_in","backchannel"):
            if abs(getattr(expected,k) - getattr(c,k)) > 1e-6:
                raise ValueError("guard failure")
        for k in ("echo","end_of_turn","will_continue","noise","phone_line","language",
                  "language_probability","sentence_complete","speaking_rate"):
            if getattr(b,k) != getattr(c,k):
                raise ValueError("unrelated head changed")
    if after.policy != parent.policy:
        raise ValueError("unexpected policy")
    for ref in (None, np.zeros(128000, np.float32)):
        a,c = [m.predict(x, agent_audio=ref,agent_speaking=True) for m in (parent,after)]
        if abs(a.barge_in - c.barge_in) > 1e-6 or abs(a.backchannel - c.backchannel) > 1e-6:
            raise ValueError("absent reference changed the floor decision")
    trial.rename(FINAL)
    report = dict(sha256=sha(FINAL), parent=sha(SOURCE), unguarded=sha(DEST), bytes=FINAL.stat().st_size,
                  defaults=vars(after.policy), code=sha(__file__), minimum_train_history=min_history,
                  outputs=[o.name for o in graph.graph.output], checks_seconds=[.8,2,3,4,8])
    with (FINAL.parent/"package.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__ == "__main__":
    main()
