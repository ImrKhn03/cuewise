"""Masked multi-task loss: each example trains only the heads its event has labels for."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import IGNORE


def masked_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor | None:
    mask = ~torch.isnan(targets)
    if not mask.any():
        return None
    return F.binary_cross_entropy_with_logits(logits[mask], targets[mask])


def cuewise_loss(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
                 weights: dict[str, float] | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or {"end_of_turn": 1.0, "will_continue": 1.0, "floor": 1.0, "complete": 1.0}
    parts: dict[str, torch.Tensor] = {}
    for head in ("end_of_turn", "will_continue", "complete"):
        if head not in outputs or head not in batch:
            continue
        loss = masked_bce(outputs[head], batch[head])
        if loss is not None:
            parts[head] = loss
    if (batch["floor"] != IGNORE).any():
        parts["floor"] = F.cross_entropy(outputs["floor"], batch["floor"], ignore_index=IGNORE)
    if not parts:
        zero = outputs["end_of_turn"].sum() * 0.0
        return zero, {}
    total = sum(weights[name] * value for name, value in parts.items())
    return total, {name: float(value.detach()) for name, value in parts.items()}
