"""Tests for the parallel downloader's controller and queue (no network)."""
import threading
import time
from pathlib import Path

import audio_fetch as A
import parallel_fetch as P
from parallel_fetch import Window, decide

KB = 1000.0


def test_clean_first_window_steps_up():
    assert decide([Window(4, 500 * KB, 0)], max_level=8, settled=False) == (8, False)


def test_step_up_that_pays_off_is_kept_at_max():
    assert decide([Window(4, 500 * KB, 0), Window(8, 900 * KB, 1)], 8, False) == (8, True)


def test_step_up_without_gain_falls_back():
    assert decide([Window(4, 500 * KB, 0), Window(8, 520 * KB, 0)], 8, False) == (4, True)


def test_errors_after_step_up_fall_back_to_last_clean_level():
    assert decide([Window(4, 500 * KB, 0), Window(8, 900 * KB, 9)], 8, False) == (4, True)


def test_errors_with_no_clean_history_halve():
    assert decide([Window(4, 300 * KB, 7)], 8, False) == (2, True)


def test_settled_level_holds_until_errors_rise():
    hist = [Window(4, 500 * KB, 0), Window(8, 900 * KB, 0)]
    assert decide(hist + [Window(8, 880 * KB, 1)], 8, True) == (8, True)
    assert decide(hist + [Window(8, 400 * KB, 12)], 8, True) == (4, True)


def jobs(tmp_path, n):
    return [P.Job("ami", f"m{i}", f"http://x/{i}", tmp_path / f"m{i}.flac", 60.0) for i in range(n)]


def test_runner_respects_concurrency_limit(tmp_path):
    lock, state = threading.Lock(), {"now": 0, "max": 0}

    def fake(job, _reserved):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
        time.sleep(0.05)
        A.ON_BYTES(1000)
        with lock:
            state["now"] -= 1

    r = P.Runner(jobs(tmp_path, 12), level=3, max_level=8, tick_s=0.01, probe_s=999, fetch_one=fake,
                 free=lambda: 10**12, log=lambda m: None)
    out = r.run()
    assert out["landed"] == 12 and out["failed"] == [] and state["max"] == 3
    assert r.bytes == 12_000 and A.ON_BYTES is None


def test_failed_jobs_get_a_second_pass(tmp_path):
    seen = {}

    def flaky(job, _reserved):
        seen[job.session] = seen.get(job.session, 0) + 1
        if job.session == "m1" and seen["m1"] == 1:
            raise ConnectionError("boom")

    out = P.Runner(jobs(tmp_path, 3), level=2, max_level=2, tick_s=0.01, fetch_one=flaky,
                   free=lambda: 10**12, log=lambda m: None).run()
    assert out["landed"] == 3 and out["failed"] == [] and seen["m1"] == 2


def test_low_disk_stops_before_starting(tmp_path):
    calls = []
    out = P.Runner(jobs(tmp_path, 3), level=2, max_level=2, tick_s=0.01, fetch_one=lambda j, r: calls.append(j),
                   free=lambda: A.DISK_RESERVE_BYTES + 1000, log=lambda m: None).run()
    assert calls == [] and out["stopped"] and out["not_started"] == 3


def test_controller_steps_down_when_errors_rise(tmp_path):
    def noisy(job, _reserved):
        for _ in range(5):
            A.ON_TRANSIENT()
        time.sleep(0.03)

    r = P.Runner(jobs(tmp_path, 40), level=4, max_level=8, tick_s=0.01, probe_s=0.05, fetch_one=noisy,
                 free=lambda: 10**12, log=lambda m: None)
    r.run()
    assert r.history[0].level == 4 and r.level < 4
