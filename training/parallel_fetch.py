"""Parallel, self-tuning download of the meeting audio (headset mix; AMI first, then ICSI).

Several files download at once. A controller measures the combined rate and the
number of transient errors (HTTP 503 and similar) over ``--probe-minutes`` windows:

* it doubles the number of concurrent files (4 -> 8) only while the previous window was
  clean and the step up made the combined rate at least 20% higher;
* if a step up does not pay off, it returns to the lower level;
* if errors rise above ``ERR_MAX`` in a window, it drops to the last clean level (or halves).

Each file is still resumable and retried with exponential backoff (``audio_fetch``).
Free space is checked with every concurrent download's remaining bytes reserved; below
5 GB no new file starts and the run stops. Files that fail get one more pass at the end.

Usage (manifests must exist; see prepare_ami.py / prepare_icsi.py):
    .venv/bin/python -u parallel_fetch.py --corpora ami icsi --parallel 4 --max-parallel 8
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import audio_fetch as A
from corpus import DATA_DIR, SAMPLE_RATE

ERR_MAX = 3  # transient errors per window before backing off
GAIN = 1.2  # a higher level must be at least this much faster to be kept


@dataclass(frozen=True)
class Job:
    corpus: str
    session: str
    url: str
    final: Path  # .flac or .wav under DATA_DIR
    seconds: float  # annotated duration; a finished file must be at least this long

    @property
    def est_bytes(self) -> int:
        return int(self.seconds * SAMPLE_RATE * 2 * 1.03)

    @property
    def part(self) -> Path:
        return self.final.with_suffix(".wav.part")


@dataclass(frozen=True)
class Window:
    level: int
    rate: float  # combined bytes/s
    errors: int  # transient errors


def decide(history: list[Window], max_level: int, settled: bool) -> tuple[int, bool]:
    """Next concurrency level and whether probing is over, from the windows so far."""
    cur = history[-1]
    if cur.errors > ERR_MAX:
        clean_lower = [w.level for w in history if w.errors <= ERR_MAX and w.level < cur.level]
        return (max(clean_lower) if clean_lower else max(1, cur.level // 2)), True
    if settled:
        return cur.level, True
    prev = next((w for w in reversed(history[:-1]) if w.level < cur.level), None)
    if prev is not None and cur.rate < GAIN * prev.rate:
        return prev.level, True
    if cur.level * 2 <= max_level:
        return cur.level * 2, False
    return cur.level, True


class Runner:
    def __init__(self, jobs: list[Job], fmt: str = "flac", level: int = 4, max_level: int = 8,
                 probe_s: float = 300.0, tick_s: float = 5.0,
                 fetch_one: Callable[[Job, int], None] | None = None,
                 free: Callable[[], int] | None = None, log: Callable[[str], None] = A._log):
        self.queue = collections.deque(jobs)
        self.total_est = sum(j.est_bytes for j in jobs if not j.final.exists())
        self.fmt, self.level, self.max_level = fmt, level, max(level, max_level)
        self.probe_s, self.tick_s, self.log = probe_s, tick_s, log
        self.fetch_one = fetch_one or self._fetch
        self.free = free or (lambda: A.free_bytes(DATA_DIR))
        self.cond = threading.Condition()
        self.active = self.reserved = self.bytes = self.errors = 0
        self.stop_reason: str | None = None
        self.landed: list[str] = []
        self.failed: dict[str, str] = {}
        self.retry: list[Job] = []
        self.history: list[Window] = []

    # -- hooks called from download threads --
    def add_bytes(self, n: int) -> None:
        with self.cond:
            self.bytes += n

    def add_error(self) -> None:
        with self.cond:
            self.errors += 1

    def _fetch(self, job: Job, reserved_elsewhere: int) -> None:
        if job.final.exists() and A.audio_seconds(job.final) < job.seconds - 1.0:
            self.log(f"[{job.corpus}] {job.final.name} is shorter than its annotations; re-downloading")
            job.final.unlink()
        A.download(job.url, job.final.with_suffix(".wav"), fmt=self.fmt, reserved_elsewhere=reserved_elsewhere)

    def _worker(self) -> None:
        while True:
            with self.cond:
                while self.stop_reason is None and self.queue and self.active >= self.level:
                    self.cond.wait(1.0)
                if self.stop_reason is not None or not self.queue:
                    return
                job = self.queue.popleft()
                have = job.part.stat().st_size if job.part.exists() else 0
                need = 0 if job.final.exists() else max(0, job.est_bytes - have)
                if self.free() - self.reserved - need < A.DISK_RESERVE_BYTES:
                    self.stop_reason = f"free space would drop below 5 GB ({self.free() / 1e9:.1f} GB free)"
                    self.queue.appendleft(job)
                    self.cond.notify_all()
                    return
                self.active += 1
                self.reserved += need
                others = self.reserved - need
            try:
                self.fetch_one(job, others)
                with self.cond:
                    self.landed.append(job.session)
                    self.failed.pop(job.session, None)
                self.log(f"[{job.corpus}] landed {job.final.name} ({len(self.landed)} done, "
                         f"{len(self.queue)} queued, level {self.level}, {self.free() / 1e9:.1f} GB free)")
            except A.DiskFull as err:
                with self.cond:
                    self.stop_reason = str(err)
                    self.queue.appendleft(job)
            except Exception as err:  # noqa: BLE001 - keep going, retry in pass 2
                self.log(f"[{job.corpus}] FAILED {job.session}: {err}")
                with self.cond:
                    self.failed[job.session] = str(err)
                    self.retry.append(job)
            finally:
                with self.cond:
                    self.active -= 1
                    self.reserved -= need
                    self.cond.notify_all()

    def _measure(self, t0: float, b0: int, e0: int) -> Window:
        return Window(self.level, (self.bytes - b0) / max(time.time() - t0, 1e-9), self.errors - e0)

    def run(self) -> dict:
        A.ON_BYTES, A.ON_TRANSIENT = self.add_bytes, self.add_error
        settled = self.level >= self.max_level
        self.log(f"start: {len(self.queue)} files, ~{self.total_est / 1e9:.1f} GB, level {self.level} "
                 f"(max {self.max_level}), {self.free() / 1e9:.1f} GB free")
        try:
            for _pass in (1, 2):
                threads = [threading.Thread(target=self._worker, daemon=True) for _ in range(self.max_level)]
                for t in threads:
                    t.start()
                t0, b0, e0 = time.time(), self.bytes, self.errors
                while any(t.is_alive() for t in threads):
                    time.sleep(self.tick_s)
                    if self.stop_reason is None and self.free() < A.DISK_RESERVE_BYTES:
                        with self.cond:
                            self.stop_reason = f"free space below 5 GB ({self.free() / 1e9:.1f} GB)"
                            self.cond.notify_all()
                    if time.time() - t0 >= self.probe_s:
                        w = self._measure(t0, b0, e0)
                        self.history.append(w)
                        new, settled = decide(self.history, self.max_level, settled)
                        left = max(0, self.total_est - self.bytes)
                        eta_h = left / w.rate / 3600 if w.rate > 0 else float("inf")
                        self.log(f"window: level {w.level}, {w.rate / 1e3:.0f} KB/s combined, {w.errors} transient "
                                 f"errors; ~{left / 1e9:.1f} GB left, ETA {eta_h:.1f} h -> level {new}"
                                 f"{' (settled)' if settled else ''}")
                        if new != self.level:
                            with self.cond:
                                self.level = new
                                self.cond.notify_all()
                        t0, b0, e0 = time.time(), self.bytes, self.errors
                for t in threads:
                    t.join()
                if self.stop_reason is not None or not self.retry:
                    break
                self.queue.extend(self.retry)
                self.retry = []
        finally:
            A.ON_BYTES = A.ON_TRANSIENT = None
        if self.stop_reason:
            self.log(f"STOPPED: {self.stop_reason}")
        summary = {"landed": len(self.landed), "failed": sorted(self.failed), "not_started": len(self.queue),
                   "stopped": self.stop_reason, "windows": [vars(w) for w in self.history]}
        self.log(f"DONE: {json.dumps(summary)}")
        return summary


def build_jobs(corpora: list[str], fmt: str) -> list[Job]:
    """Kept sessions per corpus, evaluation splits first, in corpus order."""
    jobs = []
    for corpus in corpora:
        mod = importlib.import_module(f"prepare_{corpus}")
        assignment = json.loads((DATA_DIR / "manifests" / corpus / "stats.json").read_text())["assignment"]
        kept = sorted((s for s in mod.load_sessions(ext=fmt) if assignment.get(s.session, "dropped") != "dropped"),
                      key=lambda s: (A.SPLIT_ORDER[assignment[s.session]], s.session))
        jobs += [Job(corpus, s.session, mod.AUDIO_URL.format(m=s.session), DATA_DIR / s.audio_path, s.duration)
                 for s in kept]
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", default=["ami", "icsi"])
    ap.add_argument("--format", choices=("flac", "wav"), default="flac")
    ap.add_argument("--parallel", type=int, default=4, help="concurrent files to start with")
    ap.add_argument("--max-parallel", type=int, default=8)
    ap.add_argument("--probe-minutes", type=float, default=5.0)
    ap.add_argument("--max-download-gb", type=float, default=20.0)
    args = ap.parse_args()
    jobs = build_jobs(args.corpora, args.format)
    est = sum(j.est_bytes for j in jobs if not j.final.exists())
    if est / 1e9 > args.max_download_gb:
        raise SystemExit(f"refusing: ~{est / 1e9:.1f} GB exceeds --max-download-gb {args.max_download_gb}")
    Runner(jobs, fmt=args.format, level=args.parallel, max_level=args.max_parallel,
           probe_s=args.probe_minutes * 60).run()


if __name__ == "__main__":
    main()
