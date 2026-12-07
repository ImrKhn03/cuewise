"""Resumable, retried audio download for the meeting corpora (used by ``corpus.run``).

Downloads go to ``data/`` (git-ignored). ``--audio-format flac`` transcodes each WAV
losslessly with ffmpeg and deletes it, so peak extra disk use is one meeting.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from corpus import DATA_DIR, SAMPLE_RATE

USER_AGENT = "cuewise-data-prep/0.1"
DISK_RESERVE_BYTES = 5 * 1024**3  # never let a download leave less than this free

# Optional progress hooks (set by parallel_fetch.Runner): bytes received, transient errors.
ON_BYTES: Callable[[int], None] | None = None
ON_TRANSIENT: Callable[[], None] | None = None


def free_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


def _with_retries(fn, attempts: int = 6, base_delay: float = 10.0):
    """Retry transient HTTP/network failures (the Edinburgh mirror sends 503s under load)."""
    for k in range(attempts):
        try:
            return fn()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as err:
            code = getattr(err, "code", None)
            if code is not None and code not in (408, 429, 500, 502, 503, 504):
                raise
            if k == attempts - 1:
                raise
            delay = base_delay * 2**k
            if ON_TRANSIENT is not None:
                ON_TRANSIENT()
            print(f"  transient error ({err}); retrying in {delay:.0f}s", flush=True)
            time.sleep(delay)


def remote_size(url: str) -> int | None:
    def head() -> int | None:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            n = resp.headers.get("Content-Length")
        return int(n) if n else None

    return _with_retries(head)


class DiskFull(RuntimeError):
    """Raised before a download that would leave less than DISK_RESERVE_BYTES free."""


def download(url: str, dest: Path, fmt: str = "wav", stats: dict | None = None,
             reserved_elsewhere: int = 0) -> Path:
    """Fetch ``url`` to ``dest`` (resumable, retried). ``fmt="flac"`` transcodes
    losslessly and deletes the WAV, so peak disk use is one meeting. Returns the final
    path; ``stats["fetched"]`` gets the bytes transferred by this call.
    ``reserved_elsewhere``: bytes other concurrent downloads still need (disk check)."""
    final = dest.with_suffix(".flac") if fmt == "flac" else dest
    if final.exists():
        return final
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    had = part.stat().st_size if part.exists() else 0
    if not dest.exists():  # a complete WAV left by an interrupted transcode is reused
        size = remote_size(url) or 0
        if free_bytes(dest.parent) - reserved_elsewhere - max(0, size - had) < DISK_RESERVE_BYTES:
            raise DiskFull(f"{free_bytes(dest.parent) / 1e9:.1f} GB free; {url} needs "
                           f"{size / 1e9:.2f} GB and 5 GB must stay free")

        def fetch() -> None:
            have = part.stat().st_size if part.exists() else 0
            if size and have >= size:
                return
            headers = {"User-Agent": USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                with open(part, mode) as f:
                    while buf := resp.read(1 << 16):
                        f.write(buf)
                        if ON_BYTES is not None:
                            ON_BYTES(len(buf))
            got = part.stat().st_size
            if size and got < size:
                raise ConnectionError(f"short read: {got} of {size} bytes")

        _with_retries(fetch)
        if stats is not None:
            stats["fetched"] = part.stat().st_size - had
        part.rename(dest)
    if fmt == "flac":
        tmp = final.with_suffix(".flac.tmp")  # never leave a half-written .flac behind
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(dest), "-ac", "1",
             "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", "-compression_level", "8", "-f", "flac", str(tmp)],
            check=True,
        )
        tmp.rename(final)
        dest.unlink()
    return final


SPLIT_ORDER = {"test": 0, "val": 1, "train": 2}  # evaluation sets land first


def audio_seconds(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


_LOG_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _LOG_LOCK:  # download threads log concurrently
        print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def fetch_audio(corpus, sessions, assignment, audio_urls, args) -> None:
    """Download every kept session (or a test sample) via ``parallel_fetch.Runner``."""
    from parallel_fetch import Job, Runner

    kept = sorted((s for s in sessions if assignment[s.session] != "dropped"),
                  key=lambda s: (SPLIT_ORDER[assignment[s.session]], s.session))
    if args.audio == "sample":
        kept = [s for s in kept if assignment[s.session] == "test"][: args.sample_sessions]
    jobs = [Job(corpus, s.session, audio_urls[s.session], DATA_DIR / s.audio_path, s.duration) for s in kept]
    est = sum(j.est_bytes for j in jobs if not j.final.exists())
    _log(f"[{corpus}] {len(jobs)} files, ~{est / 1e9:.1f} GB to fetch; {free_bytes(DATA_DIR) / 1e9:.1f} GB free")
    if est / 1e9 > args.max_download_gb:
        raise SystemExit(f"refusing: ~{est / 1e9:.1f} GB exceeds --max-download-gb {args.max_download_gb}")
    n = getattr(args, "parallel", 1)
    Runner(jobs, fmt=args.audio_format, level=n, max_level=n).run()
