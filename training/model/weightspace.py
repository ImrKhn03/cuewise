"""Weight-space operations on model state dicts: build a model by arithmetic on trained weights, not by training.

Every model here was fine-tuned from the same starting point (the base), so its weights are "base + a change".
That change is a **task vector**: what one training run taught the model. Task vectors can be

- scaled       (WiSE-FT: keep 70% of a change to forget less of the base),
- added        (task arithmetic: one model with the skills of several runs),
- negated      (subtract a change to remove what it taught),
- averaged     (model soup: the mean of several runs, usually steadier than any one of them),
- merged with sign election (TIES: where runs disagree on the direction of a weight, the majority wins).

Only tensors the base also has take part. A head that started from random weights has no meaningful base, so it is
left out here (`skip`) and copied whole from one run by the caller (see `model.merge`).

`cut_window` is a different kind of edit: it removes weights. The audio always ends at the right edge of the 8 s
input, and each encoder position has its own row in the position table. Keeping only the table's last rows gives the
same model reading only the last seconds, with every remaining frame at the position it was trained at.

Pure tensor functions; nothing here reads data or files.
"""
from __future__ import annotations

import torch

State = dict[str, torch.Tensor]


POSITION_TABLE = "encoder.embed_positions.weight"
POSITIONS_A_SECOND = 50


def cut_window(state: State, seconds: float) -> State:
    """The same weights reading only the last `seconds` of audio: the position table keeps its last rows, every other
    tensor is shared. The cost of a read falls about in step with the window. Accuracy has to be measured."""
    table = state[POSITION_TABLE]
    rows = int(round(seconds * POSITIONS_A_SECOND))
    if abs(rows - seconds * POSITIONS_A_SECOND) > 1e-6:
        raise ValueError(f"the window must be a whole number of positions ({1 / POSITIONS_A_SECOND} s each), got {seconds} s")
    if not 1 <= rows <= table.shape[0]:
        raise ValueError(f"the window must be between {1 / POSITIONS_A_SECOND} and {table.shape[0] / POSITIONS_A_SECOND:g} s, got {seconds}")
    return {**state, POSITION_TABLE: table[-rows:].clone()}


def require_compatible(base: State, tuned: State, skip: tuple[str, ...] = ()) -> None:
    """No partial arithmetic across encoder families or different windows."""
    shared = {n for n in base if not n.startswith(skip)}
    other = {n for n in tuned if not n.startswith(skip)}
    bad = (shared ^ other) | {n for n in shared & other if base[n].shape != tuned[n].shape}
    if bad or not shared:
        raise ValueError(f"incompatible checkpoint tensors: {sorted(bad)[:5]}")


def task_vector(base: State, tuned: State, skip: tuple[str, ...] = ()) -> State:
    """tuned - base for every floating-point tensor both have, except names starting with one of `skip`."""
    return {name: tensor - base[name] for name, tensor in tuned.items()
            if name in base and not name.startswith(skip) and torch.is_floating_point(tensor)
            and tensor.shape == base[name].shape}


def group_of(name: str) -> str:
    """The part of the network a tensor belongs to: one group per encoder layer, one per other module."""
    parts = name.split(".")
    if parts[0] == "encoder" and len(parts) > 2:
        return ".".join(parts[:3]) if parts[1] == "layers" else ".".join(parts[:2])
    return parts[0]


def _factor(name: str, groups: dict[str, float] | None) -> float:
    matches = [prefix for prefix in (groups or {}) if name == prefix or name.startswith(prefix + ".")]
    return groups[max(matches, key=len)] if matches else 1.0


def scaled(vector: State, scale: float, groups: dict[str, float] | None = None) -> State:
    """vector * scale. `groups` multiplies again by name prefix (the longest match wins): {"encoder.layers.0": 0.5}
    keeps half of the first layer's change, {"encoder": 0.0} keeps none of the encoder's."""
    return {name: tensor * (scale * _factor(name, groups)) for name, tensor in vector.items()}


def combine(vectors: list[State]) -> State:
    """The sum of task vectors (task arithmetic). Scale them first; equal scales of 1/n make a model soup."""
    out: State = {}
    for vector in vectors:
        for name, tensor in vector.items():
            out[name] = out[name] + tensor if name in out else tensor.clone()
    return out


def apply(base: State, vector: State) -> State:
    """base + vector; tensors the vector does not cover are the base's own."""
    return {name: tensor + vector[name] if name in vector else tensor.clone() for name, tensor in base.items()}


def trim(vector: State, density: float) -> State:
    """Keep the largest `density` share of entries by magnitude across the whole vector; zero the rest."""
    if density >= 1.0:
        return vector
    magnitudes = torch.cat([tensor.abs().flatten() for tensor in vector.values()])
    keep = max(1, int(round(density * magnitudes.numel())))
    threshold = magnitudes.kthvalue(magnitudes.numel() - keep + 1).values
    return {name: torch.where(tensor.abs() >= threshold, tensor, torch.zeros_like(tensor)) for name, tensor in vector.items()}


def ties(vectors: list[State], density: float = 0.2) -> State:
    """TIES-merging (Yadav et al., 2023): trim each vector to its largest entries, elect a sign per weight by the
    summed values, then average only the vectors that agree with the elected sign. Small changes and outvoted
    directions no longer cancel the changes that matter."""
    trimmed = [trim(vector, density) for vector in vectors]
    out: State = {}
    for name in {n for vector in trimmed for n in vector}:
        stack = torch.stack([vector[name] for vector in trimmed if name in vector])
        elected = torch.sign(stack.sum(0))
        agree = (torch.sign(stack) == elected) & (stack != 0)
        out[name] = (stack * agree).sum(0) / agree.sum(0).clamp(min=1)
    return out


def _flat(vector: State, names: list[str]) -> torch.Tensor:
    return torch.cat([vector[name].flatten().double() for name in names]) if names else torch.zeros(0, dtype=torch.double)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    denominator = a.norm() * b.norm()
    return float(a @ b / denominator) if denominator > 0 else None


def interference(a: State, b: State, density: float = 0.2) -> dict:
    """How two task vectors relate. Cosine near 0: the runs changed the model in unrelated directions and should
    add cleanly. Clearly negative: they pull the same weights opposite ways, so adding them loses some of each.
    `sign_conflict` is the share of weights that matter to both (each run's largest `density` share) where the
    two runs disagree on the direction."""
    shared = sorted(set(a) & set(b))
    by_group: dict[str, list[str]] = {}
    for name in shared:
        by_group.setdefault(group_of(name), []).append(name)
    big_a, big_b = _flat(trim(a, density), shared), _flat(trim(b, density), shared)
    both = (big_a != 0) & (big_b != 0)
    return {"cosine": _cosine(_flat(a, shared), _flat(b, shared)),
            "sign_conflict": float((torch.sign(big_a[both]) != torch.sign(big_b[both])).double().mean()) if both.any() else None,
            "weights_important_to_both": float(both.double().mean()) if len(both) else None,
            "groups": {group: _cosine(_flat(a, names), _flat(b, names)) for group, names in sorted(by_group.items())}}


def relative_change(base: State, vector: State) -> dict[str, float]:
    """Per group, the size of the change relative to the base's weights (‖vector‖ / ‖base‖): where a run moved
    the model most."""
    by_group: dict[str, list[str]] = {}
    for name in vector:
        by_group.setdefault(group_of(name), []).append(name)
    out = {}
    for group, names in sorted(by_group.items()):
        size = _flat(base, names).norm()
        out[group] = float(_flat(vector, names).norm() / size) if size > 0 else 0.0
    return out
