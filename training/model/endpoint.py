"""Extract a pause-only graph for hosts that consume end_of_turn and will_continue.
The source stays intact. No retraining, requantization or change of input normalization.
"""
import argparse
from pathlib import Path

import onnx


def extract(source: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(target)
    model = onnx.load(source)
    graph = model.graph
    wanted = {"end_of_turn", "will_continue"}
    outputs = [o for o in graph.output if o.name in wanted]
    if {o.name for o in outputs} != wanted:
        raise ValueError("expected both Cuewise pause outputs")
    needed = set(wanted)
    nodes = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            nodes.append(node)
            needed.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(nodes))
    for items, keep in ((graph.output, wanted), (graph.input, needed), (graph.initializer, needed),
                        (graph.value_info, needed)):
        retained = [v for v in items if v.name in keep]
        del items[:]
        items.extend(retained)
    if [i.name for i in graph.input] != ["input_features"]:
        raise ValueError("pause outputs depend on extra inputs")
    for item in list(model.metadata_props):
        if item.key == "cuewise.languages":
            model.metadata_props.remove(item)
    onnx.checker.check_model(model)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        f.write(model.SerializeToString())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    extract(args.source, args.target)
