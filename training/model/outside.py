"""An outside fine-tune of our base (a Smart Turn v3.2 descendant published by someone else) as an ingredient.

Exporters name tensors differently and store linear weights as W or as W^T, so names are not used. Each tensor of
the base is paired with the file's tensor of the same shape that is closest to it. A real fine-tune stays close to
its base, so the pairing also proves the family tie: a file whose tensors do not pair off cleanly is refused.
Only tensors are read. The file's graph is never run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

SMART_TURN_PARTS = ("encoder.", "pool_attention.", "classifier.")
"""What a Smart Turn export holds. Our other heads are not in an outside file, so it leaves them unchanged."""


def onnx_arrays(path: str | Path) -> list[np.ndarray]:
    """Every float tensor stored inside an ONNX file. Weights kept in a separate file are refused."""
    tensors = onnx.load(str(path), load_external_data=False).graph.initializer
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in tensors):
        raise ValueError(f"{path}: its weights are stored outside the file")
    arrays = [numpy_helper.to_array(t) for t in tensors]
    return [a for a in arrays if a.dtype.kind == "f" and a.ndim >= 1]


def _closest(array: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray] | None:
    """(distance, the array turned the way the target is), or None when the shapes cannot match."""
    views = [array, array.T] if array.ndim == 2 else [array]
    fits = [(float(np.linalg.norm(view - target)), view) for view in views if view.shape == target.shape]
    return min(fits, key=lambda fit: fit[0]) if fits else None


def pair(base: dict[str, torch.Tensor], arrays: list[np.ndarray], limit: float = 0.1,
         margin: float = 0.5) -> tuple[dict[str, torch.Tensor], float]:
    """(the file's tensors under the base's names, the file's distance from the base as a share of the base's size).

    Raises when a base tensor has no partner of its shape, when its closest partner is not clearly closer than the
    runner-up (further than `margin` times the runner-up's distance), or when the file as a whole is further than
    `limit` from the base."""
    free = list(range(len(arrays)))
    out, gap, size = {}, 0.0, 0.0
    for name, tensor in base.items():
        target = tensor.detach().cpu().numpy()
        fits = sorted(((*fit, index) for index in free if (fit := _closest(arrays[index], target)) is not None),
                      key=lambda fit: fit[0])
        if not fits:
            raise ValueError(f"No tensor of shape {tuple(target.shape)} for {name}: not a fine-tune of this base")
        distance, view, index = fits[0]
        if len(fits) > 1 and distance > margin * fits[1][0] and not np.array_equal(view, fits[1][1]):
            raise ValueError(f"Cannot tell which tensor is {name}: the two closest are {distance:.3g} and "
                             f"{fits[1][0]:.3g} away, so this is not a fine-tune of this base")
        free.remove(index)
        out[name] = torch.from_numpy(view.copy()).to(tensor.dtype)
        gap, size = gap + distance ** 2, size + float(np.linalg.norm(target)) ** 2
    share = (gap / size) ** 0.5 if size else 0.0
    if share > limit:
        raise ValueError(f"The file is {share:.0%} away from the base (limit {limit:.0%}): not a fine-tune of it")
    return out, share


def state(path: str | Path, base: dict[str, torch.Tensor], parts: tuple[str, ...] = SMART_TURN_PARTS) -> tuple[dict[str, torch.Tensor], float]:
    """A full state for an outside ONNX fine-tune of `base`: its tensors where it has them, the base's elsewhere
    (so it brings no change to heads it does not have). Also returns its distance from the base. `parts=("encoder.",)`
    takes only the encoder: for a model trained from the same Whisper weights but not from Smart Turn, whose pooling
    and classifier started from other random numbers and so are not in our weight space."""
    body = {name: tensor for name, tensor in base.items() if name.startswith(parts)}
    paired, share = pair(body, onnx_arrays(path))
    return {**base, **paired}, share
