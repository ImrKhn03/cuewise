"""Model registry: named ONNX models with pinned URLs and SHA-256 checksums.

`resolve()` returns a local file for a model name or path. Named models are downloaded once into a cache
directory and verified before use; a file whose checksum does not match is never loaded.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    sha256: str
    license: str
    heads: tuple[str, ...]
    """Prediction heads the model outputs, in the order of its outputs when they are unnamed."""
    stand_in: bool = False
    """A third-party model used to exercise the runtime before Cuewise weights exist; never released as Cuewise."""


MODELS: dict[str, ModelSpec] = {
    # Pipecat Smart Turn v3.2 (BSD-2-Clause, Daily): end-of-turn only. Stand-in until cuewise-en-v0 is trained.
    "smart-turn-v3.2": ModelSpec(
        name="smart-turn-v3.2",
        url="https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx",
        sha256="2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f",
        license="BSD-2-Clause",
        heads=("end_of_turn",),
        stand_in=True,
    ),
}


class ModelError(RuntimeError):
    pass


def cache_dir(override: str | os.PathLike | None = None) -> Path:
    return Path(override or os.environ.get("CUEWISE_CACHE") or Path.home() / ".cache" / "cuewise")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(model: str | os.PathLike, cache: str | os.PathLike | None = None) -> tuple[Path, ModelSpec | None]:
    """Return (local file, spec). A local file that is a registered model (same checksum) gets that model's spec;
    any other file gets None and its heads are taken from its output names."""
    candidate = Path(model)
    if candidate.suffix == ".onnx" and candidate.exists():
        digest = sha256(candidate)
        return candidate, next((spec for spec in MODELS.values() if spec.sha256 == digest), None)
    spec = MODELS.get(str(model))
    if spec is None:
        raise ModelError(f"Unknown model {model!r}; known: {', '.join(sorted(MODELS))}, or pass a path to an .onnx file")
    target = cache_dir(cache) / f"{spec.name}.onnx"
    if target.exists():
        if sha256(target) == spec.sha256:
            return target, spec
        target.unlink()  # corrupted or replaced: fetch again
    if os.environ.get("CUEWISE_OFFLINE") == "1":
        raise ModelError(f"{spec.name} is not cached and CUEWISE_OFFLINE=1 forbids downloading it")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".part") as part:
        with urllib.request.urlopen(spec.url, timeout=60) as response:
            for block in iter(lambda: response.read(1 << 20), b""):
                part.write(block)
    partial = Path(part.name)
    if sha256(partial) != spec.sha256:
        partial.unlink()
        raise ModelError(f"Checksum mismatch for {spec.name}; the download was discarded")
    partial.replace(target)
    return target, spec
