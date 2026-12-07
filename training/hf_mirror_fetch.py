"""Fetch the meeting audio from Hugging Face mirrors (much faster than Edinburgh).

Mirrors (both CC BY 4.0, not gated; checked 2026-12-06):
* AMI  - ``diarizers-community/ami`` config ``ihm``: 25 parquet shards (10.3 GB), one row
  per meeting whose ``audio`` column holds the full ``<meeting>.Mix-Headset.wav``.
  Each shard is checked against its published SHA-256, its meetings are written as
  ``data/ami/audio/<meeting>.Mix-Headset.flac``, and the shard is deleted. A meeting
  that is already on disk (e.g. from Edinburgh) is compared sample by sample instead.
* ICSI - ``aaronyee/icsi-meeting-corpus``: ``Signals/<m>/<m>.interaction.wav`` (the
  original distribution). ``verify_icsi`` compares the mirror with audio fetched from
  Edinburgh before anything else is used; the files then go through
  ``parallel_fetch.Runner`` (resumable, retried, 5 GB disk floor).

Usage:
    .venv/bin/python -u hf_mirror_fetch.py --verify-icsi --edinburgh-bed005-head PATH
    .venv/bin/python -u hf_mirror_fetch.py --ami --icsi [--reuse SHARD=LOCAL_PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import audio_fetch as A
from corpus import DATA_DIR

AMI_REPO, ICSI_REPO = "diarizers-community/ami", "aaronyee/icsi-meeting-corpus"
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
log = A._log


def hf_tree(repo: str, path: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}?recursive=true"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": A.USER_AGENT}), timeout=60) as r:
        return [x for x in json.load(r) if x.get("type") == "file"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def pcm(src: str, data: bytes | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", src, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"]
    out = subprocess.run(cmd, input=data, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.int16)


def max_diff(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    return int(np.abs(a[:n].astype(np.int32) - b[:n]).max()) if n else -1


def kept_sessions(corpus: str) -> dict[str, float]:
    """Kept session -> annotated duration (s), from the manifests' stats."""
    import importlib

    assignment = json.loads((DATA_DIR / "manifests" / corpus / "stats.json").read_text())["assignment"]
    mod = importlib.import_module(f"prepare_{corpus}")
    return {s.session: s.duration for s in mod.load_sessions() if assignment.get(s.session) not in (None, "dropped")}


# --- AMI -----------------------------------------------------------------------------


class AmiWriter:
    def __init__(self, wanted: dict[str, float]):
        self.wanted, self.lock = wanted, threading.Lock()
        self.written, self.verified, self.mismatch, self.skipped, self.short = [], [], [], [], []

    def row(self, wav_name: str, data: bytes) -> None:
        meeting = wav_name.split(".")[0]
        if meeting not in self.wanted:
            with self.lock:
                self.skipped.append(meeting)
            return
        final = DATA_DIR / "ami" / "audio" / f"{meeting}.Mix-Headset.flac"
        src = pcm("pipe:0", data)
        if final.exists():
            d = max_diff(src, pcm(str(final)))
            same = d == 0 and len(src) == len(pcm(str(final)))
            with self.lock:
                (self.verified if same else self.mismatch).append(meeting)
            log(f"[ami] {meeting}: already on disk; HF copy {'identical' if same else f'DIFFERS (max diff {d})'}")
            return
        if A.free_bytes(DATA_DIR) < A.DISK_RESERVE_BYTES:
            raise A.DiskFull(f"free space below 5 GB before writing {meeting}")
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_suffix(".flac.tmp")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "s16le", "-ar", "16000", "-ac", "1",
                        "-i", "pipe:0", "-compression_level", "8", "-f", "flac", str(tmp)], input=src.tobytes(), check=True)
        back = pcm(str(tmp))
        if len(back) != len(src) or max_diff(back, src) != 0:
            tmp.unlink()
            raise RuntimeError(f"{meeting}: FLAC round trip is not lossless")
        tmp.rename(final)
        secs = len(src) / 16000
        with self.lock:
            self.written.append(meeting)
            if secs < self.wanted[meeting] - 1.0:
                self.short.append(meeting)
        log(f"[ami] wrote {final.name} ({secs / 60:.1f} min, {final.stat().st_size / 1e6:.0f} MB)")


def fetch_ami(parallel: int, reuse: dict[str, Path]) -> AmiWriter:
    wanted = kept_sessions("ami")
    shards = sorted(hf_tree(AMI_REPO, "ihm"), key=lambda x: (not x["path"].split("/")[1].startswith("test"),
                                                             not x["path"].split("/")[1].startswith("validation"),
                                                             x["path"]))
    writer = AmiWriter(wanted)
    log(f"[ami] {len(shards)} shards, {sum(x['size'] for x in shards) / 1e9:.1f} GB; {len(wanted)} meetings wanted")
    shard_dir = DATA_DIR / "ami" / "hf_shards"

    def one(entry: dict) -> None:
        path = entry["path"]
        local = reuse.get(path)
        own = local is None
        if own:
            local = A.download(HF.format(repo=AMI_REPO, path=path), shard_dir / Path(path).name, fmt="raw")
        if sha256(local) != entry["lfs"]["oid"]:
            raise RuntimeError(f"{path}: SHA-256 does not match the published LFS oid")
        try:
            for batch in pq.ParquetFile(local).iter_batches(batch_size=1, columns=["audio"]):
                a = batch.column("audio")[0].as_py()
                writer.row(a["path"], a["bytes"])
        finally:
            if own:
                local.unlink(missing_ok=True)
        log(f"[ami] shard {path} done (sha256 ok)")

    with ThreadPoolExecutor(parallel) as pool:
        for fut in [pool.submit(one, e) for e in shards]:
            fut.result()
    missing = sorted(set(wanted) - set(writer.written) - set(writer.verified) - set(writer.mismatch))
    log(f"[ami] DONE: written {len(writer.written)}, already-on-disk identical {len(writer.verified)}, "
        f"differing {writer.mismatch}, not in our manifests {sorted(set(writer.skipped))}, "
        f"shorter than annotations {writer.short}, missing from mirror {missing}")
    return writer


# --- ICSI ----------------------------------------------------------------------------


def verify_icsi(bed005_head: Path | None) -> bool:
    """Compare the mirror with Edinburgh: full Bed006 (samples) and Bed005's first bytes."""
    ok = True
    ed6 = DATA_DIR / "icsi" / "audio" / "Bed006.interaction.flac"
    if ed6.exists():
        tmp = DATA_DIR / "icsi" / "hf_verify" / "Bed006.interaction.wav"
        A.download(HF.format(repo=ICSI_REPO, path="Signals/Bed006/Bed006.interaction.wav"), tmp, fmt="raw")
        info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate,channels,codec_name",
                               "-of", "csv=p=0", str(tmp)], capture_output=True, text=True).stdout.strip()
        x, y = pcm(str(tmp)), pcm(str(ed6))
        d = max_diff(x, y)
        same = d == 0 and len(x) == len(y)
        log(f"[icsi] verify Bed006: mirror {info}; {len(x)} vs Edinburgh {len(y)} samples; max diff {d} "
            f"-> {'IDENTICAL' if same else 'DIFFERENT'}")
        tmp.unlink()
        ok &= same
    if bed005_head is not None and bed005_head.exists():
        n = bed005_head.stat().st_size
        req = urllib.request.Request(HF.format(repo=ICSI_REPO, path="Signals/Bed005/Bed005.interaction.wav"),
                                     headers={"User-Agent": A.USER_AGENT, "Range": f"bytes=0-{n - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            head = r.read()
        same = head == bed005_head.read_bytes()
        log(f"[icsi] verify Bed005 first {n / 1e6:.0f} MB (Edinburgh partial, header included): "
            f"{'BYTE-IDENTICAL' if same else 'DIFFERENT'}")
        ok &= same
    return ok


def fetch_icsi(parallel: int) -> dict:
    from parallel_fetch import Job, Runner

    wanted = kept_sessions("icsi")
    files = [x for x in hf_tree(ICSI_REPO, "Signals") if x["path"].endswith(".interaction.wav")]
    meetings = sorted(Path(x["path"]).name.split(".")[0] for x in files)
    log(f"[icsi] mirror has {len(meetings)} interaction files; {len(set(wanted) - set(meetings))} kept meetings missing")
    jobs = [Job("icsi", m, HF.format(repo=ICSI_REPO, path=f"Signals/{m}/{m}.interaction.wav"),
                DATA_DIR / "icsi" / "audio" / f"{m}.interaction.flac", wanted.get(m, 0.0)) for m in meetings]
    return Runner(jobs, fmt="flac", level=parallel, max_level=parallel, probe_s=300).run()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify-icsi", action="store_true")
    ap.add_argument("--edinburgh-bed005-head", type=Path)
    ap.add_argument("--ami", action="store_true")
    ap.add_argument("--icsi", action="store_true")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--reuse", action="append", default=[], help="SHARD_PATH=LOCAL_FILE (sha256-checked)")
    args = ap.parse_args()
    if args.verify_icsi and not verify_icsi(args.edinburgh_bed005_head):
        raise SystemExit("ICSI mirror differs from Edinburgh: not using it")
    if args.ami:
        fetch_ami(args.parallel, {k: Path(v) for k, v in (r.split("=", 1) for r in args.reuse)})
    if args.icsi:
        fetch_icsi(args.parallel)


if __name__ == "__main__":
    main()
