"""Initialise CuewiseNet from Smart Turn v3.2's full-precision ONNX (BSD-2-Clause, Daily; notice in NOTICE).

The fp32 export keeps PyTorch parameter names under an ``inner.`` prefix, so the encoder, attention pooling and
end-of-turn classifier load directly. The will_continue and floor heads start fresh.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import onnx
import torch
from onnx import numpy_helper

from .network import CuewiseNet

SMART_TURN_FP32 = {
    "url": "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-gpu.onnx",
    "sha256": "ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be",
}


@dataclass
class WarmStartReport:
    loaded: list[str] = field(default_factory=list)
    fresh: list[str] = field(default_factory=list)
    """Model parameters with no Smart Turn counterpart (the new heads)."""
    unused: list[str] = field(default_factory=list)
    """Smart Turn tensors the model has no place for."""
    mismatched: list[str] = field(default_factory=list)


def _matmul_order(layers: int) -> list[str]:
    """Linear layers without a named weight, in the order the exported graph runs them."""
    per_layer = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2"]
    return [f"encoder.layers.{i}.{name}.weight" for i in range(layers) for name in per_layer] + [
        "pool_attention.0.weight", "pool_attention.2.weight"]


def smart_turn_tensors(onnx_path: str | Path, layers: int = 4) -> dict[str, torch.Tensor]:
    """Named tensors keep their names; linear weights the exporter stored as anonymous MatMul operands (as
    W^T, in execution order) are mapped back by position and transposed."""
    graph = onnx.load(str(onnx_path)).graph
    arrays = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    tensors = {name.removeprefix("inner."): torch.from_numpy(a.copy()) for name, a in arrays.items()
               if name.startswith("inner.")}
    anonymous = [next(i for i in node.input if i in arrays and not i.startswith("inner."))
                 for node in graph.node if node.op_type == "MatMul"
                 and any(i in arrays and not i.startswith("inner.") and arrays[i].ndim == 2 for i in node.input)]
    order = _matmul_order(layers)
    if len(anonymous) != len(order):
        raise ValueError(f"Expected {len(order)} anonymous linear weights, found {len(anonymous)}")
    for name, operand in zip(order, anonymous):
        tensors[name] = torch.from_numpy(arrays[operand].T.copy())
    return tensors


def load_smart_turn(model: CuewiseNet, onnx_path: str | Path) -> WarmStartReport:
    source, target = smart_turn_tensors(onnx_path), model.state_dict()
    report, update = WarmStartReport(), {}
    for name, tensor in source.items():
        if name not in target:
            report.unused.append(name)
        elif tuple(target[name].shape) != tuple(tensor.shape):
            report.mismatched.append(f"{name}: {tuple(tensor.shape)} vs {tuple(target[name].shape)}")
        else:
            update[name] = tensor
            report.loaded.append(name)
    if getattr(model, "complete_head", None) is not None:  # "sentence complete" starts as Smart Turn's own head
        for name in [n for n in update if n.startswith("classifier.")]:
            twin = "complete_head." + name.removeprefix("classifier.")
            update[twin] = update[name].clone()
            report.loaded.append(twin)
    report.fresh = sorted(set(target) - set(update))
    model.load_state_dict(update, strict=False)
    return report
