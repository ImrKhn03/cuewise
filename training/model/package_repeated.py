"""Create separate repeated-read candidates after locking the validation fit."""
import argparse
import json
from pathlib import Path

from .copy_readout import build
from .integrity import sha
from .record_reads import GRAPHS
from .repeated import inputs
from .verify_copy import check


def package(folder, root, endpoint):
    fit = json.loads((folder / "fit.json").read_text())
    if fit["inputs"] != inputs(folder):
        raise ValueError("selection inputs changed")
    target = folder / "selected"
    target.mkdir(exist_ok=False)
    report = {}
    for name, parent in (("full", GRAPHS["full"]), ("fast", GRAPHS["fast"]), ("pause", endpoint)):
        choice = fit["choices"]["fast" if name == "pause" else name]
        baseline = choice["settings"]
        policy = target / f"{name}.toml"
        policy.write_text(f'[cuewise]\nend_of_turn_threshold = {baseline["threshold"]}\n'
                          f'silence_slope = {baseline["slope"]}\nreply_timeout_ms = 1500\n')
        output = target / f"{name}-copy.onnx"
        build(parent, output, **choice["copy"])
        report[name] = dict(parent=sha(parent), policy=sha(policy), verification=check(output, 64, root))
        print(name, report[name], flush=True)
    (target / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", default=Path("training/data"), type=Path)
    parser.add_argument("--endpoint", default=Path("runs/endpoint-v08/cuewise-pause.int8.onnx"), type=Path)
    package(**vars(parser.parse_args()))
