"""Audit a local Cuewise checkpoint without running audio or accessing the test sets."""
import argparse
import json
from pathlib import Path

import torch

from .integrity import sha
from .network import net_for
from .weightspace import relative_change, require_compatible, task_vector


def inspect(path: Path, base: Path | None = None) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "encoder.conv1.weight" not in state:
        raise ValueError("not a Cuewise turn checkpoint")
    model = net_for(state)
    model.load_state_dict(state, strict=True)
    bad = [k for k, v in state.items() if not torch.isfinite(v).all()]
    if bad:
        raise ValueError(f"non-finite tensors: {bad}")
    modules = {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}
    info = {"file": str(path), "sha256": sha(path), "parameters": sum(modules.values()),
            "modules": modules, "window_s": model.window_seconds,
            "width": model.encoder.config.d_model, "layers": len(model.encoder.layers)}
    if base:
        start = torch.load(base, map_location="cpu", weights_only=True)
        require_compatible(start, state)
        info["base_sha256"] = sha(base)
        info["relative_change"] = relative_change(start, task_vector(start, state))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(inspect(args.checkpoint, args.base), indent=2))
