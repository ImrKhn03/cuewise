"""The model files the console can load: release and full builds under runs/, measured previews, and the Smart Turn
baseline when it is cached."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

VARIANTS = ("candidate", "timed", "voice")   # build folders under runs/full-v*/ that hold a finished file


@dataclass(frozen=True)
class ModelFile:
    id: str
    label: str
    path: Path
    version: tuple[int, int, int]
    rank: int
    digest: str | None = None


def version_of(folder: str) -> tuple[int, int, int] | None:
    """full-v097 -> (0, 9, 7), full-v09 -> (0, 9, 0), release-v0.8 -> (0, 8, 0)."""
    match = re.fullmatch(r"full-v(\d)(\d)(\d*)", folder)
    if match:
        return int(match[1]), int(match[2]), int(match[3] or 0)
    match = re.fullmatch(r"release-v(\d+)\.(\d+)(?:\.(\d+))?", folder)
    return (int(match[1]), int(match[2]), int(match[3] or 0)) if match else None


def discover(root: Path, cache: Path | None = None) -> list[ModelFile]:
    """The model files on this computer, the newest version first. The first one is the page's default."""
    found = []

    def name(version):
        return "v%d.%d" % version[:2] + (f".{version[2]}" if version[2] else "")

    for path in root.glob("runs/full-v*/*/cuewise-full.onnx"):
        version, variant = version_of(path.parents[1].name), path.parent.name
        if version and variant in VARIANTS:
            found.append(ModelFile(path.relative_to(root).as_posix(), f"Full {name(version)} ({variant})", path,
                                   version, VARIANTS.index(variant)))
    for path in root.glob("runs/release-v*/*.onnx"):
        version = version_of(path.parent.name)
        if version:
            kind = "Fast" if "fast" in path.name else "Full"
            small = ".int8." in path.name
            found.append(ModelFile(path.relative_to(root).as_posix(),
                                   f"{kind} {name(version)} ({'int8' if small else 'float'})", path, version,
                                   (0 if small else 2) + (kind == "Fast")))
    baseline = (cache or Path.home() / ".cache" / "cuewise") / "smart-turn-v3.2.onnx"
    if baseline.exists():
        found.append(ModelFile("baseline/smart-turn-v3.2", "Smart Turn v3.2 (baseline, end of turn only)", baseline,
                               (0, 0, 0), 0))
    found.sort(key=lambda m: (tuple(-v for v in m.version), m.rank, m.id))
    # Read on each discovery so a new measured preview doesn't require
    # restarting the console, clearing keys or touching the current call.
    catalog = root/"examples/mic_console/previews.json"
    if catalog.is_file():
        previews = json.loads(catalog.read_text(encoding="utf-8"))
        for name, entry in previews.items():
            if (not re.fullmatch(r"[a-z0-9-]{1,64}", name) or name in VARIANTS
                    or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
                raise ValueError("Invalid console preview entry")
            path = root/"runs/full-v098"/name/"cuewise-full.onnx"
            if path.is_file() and path.resolve().is_relative_to(root.resolve()):
                found.append(ModelFile(path.relative_to(root).as_posix(), entry["label"],
                                       path, (0,9,8), 99, entry["sha256"]))
    return found
