"""Identities for experiment inputs and checks for reuse of evaluation recordings."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path


def fingerprint(*values) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


@lru_cache(maxsize=8192)
def _sha(path: Path, size: int, modified: int, changed: int) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sha(path: Path) -> str:
    path = Path(path).expanduser().resolve()
    s = path.stat()
    return _sha(path, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def dataset_key(records, root: Path, *, paired=False) -> str:
    """Include row order, labels, changing source availability and actual audio bytes."""
    paths = {r[k] for r in records for k in ("audio_path", "ihm_path", "ihm_source", "agent_path") if r.get(k)}
    if paired:
        from prepare_derived import partner
        paths.update(partner(p) for p in list(paths) if ".ch" in p)
    audio = {p: sha(root / p) if (root / p).is_file() else None for p in paths}
    return fingerprint(records, audio)


def input_version(*modules: str) -> str:
    """Invalidate features when the extractor, data reader or the experiment changes."""
    from cuewise import _whisper_features
    return fingerprint(sha(Path(_whisper_features.__file__)),
                       [sha(Path(__file__).with_name(m + ".py")) for m in ("data", "network", "augment", *modules)])


def keys(row: dict):
    # A parquet shard/session can contain unrelated speakers. The row is the source clip.
    if row.get("id") is not None:
        yield ("id", row["id"])
    if row.get("audio_row") is not None:
        yield ("clip", row.get("audio_path"), row["audio_row"])
        return
    corpus = row.get("corpus")
    for field in ("session", "speaker_global", "group"):
        if row.get(field):
            yield (field, corpus, row[field])
    for field in ("audio_path", "ihm_path", "ihm_source"):
        if row.get(field):
            yield ("audio", row[field])


def train_files(spec: str) -> set[Path]:
    return {Path(d.split("*")[0]).expanduser() / "train.jsonl" for d in spec.split(",") if d}


def training_sources(checkpoint: Path, seen=frozenset()) -> set[Path]:
    """Follow continued runs, merged runs, refitted heads and cut windows."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if checkpoint in seen:
        raise ValueError(f"cyclic checkpoint history: {checkpoint}")
    folder = checkpoint.parent
    sources = checkpoint.with_name(checkpoint.name + ".sources.json")
    if sources.exists():
        info = json.loads(sources.read_text())
        if info["sha256"] != sha(checkpoint) or not info["training"]:
            raise ValueError(f"invalid checkpoint provenance for {checkpoint}")
        for path, digest in info["training"].items():
            if sha(Path(path)) != digest:
                raise ValueError(f"changed training manifest for {checkpoint}")
        return {Path(p) for p in info["training"]}
    config = folder / "config.json"
    sidecar = checkpoint.with_name(checkpoint.name + ".reseat.json")
    if sidecar.exists():
        info = json.loads(sidecar.read_text())
    elif config.exists():
        info = json.loads(config.read_text())
    elif (folder / "report.json").exists():
        info = json.loads((folder / "report.json").read_text())
    else:
        raise ValueError(f"missing training history for {checkpoint}")
    spec = info.get("trained_on") or info.get("manifests")
    if not spec and sidecar.exists() and info.get("clips"):
        # Earlier reseats recorded manifest directory names and per-set counts.
        spec = ",".join(str(Path("training/data/manifests") / name) for name in info["clips"])
    if not spec and info.get("fitted") == ["floor_head"] and info.get("checkpoint"):
        # Legacy floor-only refits did not change either pause output.
        return training_sources(Path(info["checkpoint"]), seen | {checkpoint})
    if not spec:
        raise ValueError(f"unknown training manifests for {checkpoint}")
    files = train_files(spec)
    parent = info.get("init") or info.get("checkpoint")
    if parent:
        path = Path(parent).expanduser().resolve()
        if path.parent != folder or path.name != "open-start.pt":
            files |= training_sources(path, seen | {checkpoint})
    return files


def record_sources(checkpoint: Path, sources: set[Path]) -> None:
    data = {"sha256": sha(checkpoint), "training": {str(p.resolve()): sha(p) for p in sorted(sources)}}
    checkpoint.with_name(checkpoint.name + ".sources.json").write_text(json.dumps(data, indent=2))


class SplitGuard:
    """Index the smaller evaluation split and stream each distinct training manifest once."""

    def __init__(self, evaluation):
        self.held = {key for row in evaluation for key in keys(row)}
        self.checked = set()
        if not self.held:
            raise ValueError("no identifiable validation examples")

    def check_rows(self, rows, source="selected training data") -> None:
        for row in rows:
            match = next((key for key in keys(row) if key in self.held), None)
            if match:
                raise ValueError(f"training/validation overlap ({match[0]}) in {source}")

    def check(self, files) -> None:
        for path in sorted(files):
            path = path.resolve()
            if path in self.checked:
                continue
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing or empty training manifest: {path}")
            with path.open() as f:
                self.check_rows((json.loads(line) for line in f if line.strip()), path)
            self.checked.add(path)

    def checkpoint(self, path: Path) -> None:
        self.check(training_sources(path))
