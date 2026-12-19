"""Freeze the measured repeated-read timing in one self-contained ONNX graph."""
import json
from pathlib import Path

import onnx
from cuewise import Cuewise, Policy
from .full_records import OUT
from .integrity import sha


def main():
    source = OUT / "cuewise-full-v09.int8.onnx"
    destination = OUT / "candidate" / "cuewise-full.onnx"
    report = json.loads((OUT / "followup.json").read_text())
    if sha(source) != report["graphs"]["full"]:
        raise ValueError("follow-up used a different model")
    policy = Policy(**json.loads((OUT / "timing.json").read_text())["policy"])
    if policy.reply_timeout_ms != 1500:
        raise ValueError("unexpected timeout")
    graph = onnx.load(source)
    props = {p.key: p.value for p in graph.metadata_props}
    props.update({"cuewise.silence_slope": str(policy.silence_slope),
                  "cuewise.end_of_turn_threshold": str(policy.threshold),
                  "cuewise.recommended_barge_in_threshold": str(policy.barge_in_threshold)})
    onnx.helper.set_model_props(graph, props)
    onnx.checker.check_model(graph, full_check=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as f:
        f.write(graph.SerializeToString())
    if onnx.load(destination).graph != onnx.load(source).graph:
        raise ValueError("graph changed during packaging")
    loaded = Cuewise.load(destination, policy=Policy(barge_in_threshold=policy.barge_in_threshold))
    if loaded.policy != policy or Cuewise.load(destination, one_read=True).policy != Cuewise.load(source, one_read=True).policy:
        raise ValueError("runtime policy mismatch")
    metadata = dict(onnx=str(destination), sha256=sha(destination), bytes=destination.stat().st_size,
                    settings=props, validated_graph_sha256=sha(source), unchanged_graph=True)
    (OUT / "package.json").write_text(json.dumps(metadata, indent=2))
    print(metadata)


if __name__ == "__main__":
    main()
