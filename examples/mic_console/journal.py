"""A record of each test call on disk, one JSON object per line, so a call can be looked at and compared after it ended.

The page sends what it shows in "What happened" (model reads with all outputs, replies, holds, interruptions, the agent's
turns with their timings); the console adds how the call was set up and any request it refused or failed. Keys never
reach the file: the page's record holds none, and error texts are already free of keys. With masking on, only the
masked words of a caller turn are kept. Files go to runs/mic-console/, which git ignores.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

LARGEST_LINE = 64 * 1024          # a line longer than this is replaced by a short note
LARGEST_FILE = 20 * 1024 * 1024   # a call that reaches this stops being recorded, with a note
MOST_ENTRIES = 300                # per request from the page


def entries(payload) -> list[dict]:
    """The lines the page sends: {"entries": [{...}, ...]}."""
    items = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(items, list) or len(items) > MOST_ENTRIES or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"entries must be a list of at most {MOST_ENTRIES} objects")
    return items


class Journal:
    """The file of the test call in progress. Only that call can write to it."""

    def __init__(self, folder: Path | None):
        self.folder, self.lock = folder, threading.Lock()
        self.path = self.sid = self.header = None
        self.size, self.full = 0, False

    def begin(self, sid: str, about: dict) -> Path | None:
        """Names the file of a new test call and returns its path, or None when recording is off. The file is only
        written once the call has something to record, so a call opened and closed without a sound leaves none."""
        if self.folder is None:
            return None
        with self.lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.path = self.folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{sid[:8]}.jsonl"
            self.sid, self.size, self.full = sid, 0, False
            self.header = dict(type="session", started=time.strftime("%Y-%m-%d %H:%M:%S"), **about)
        return self.path

    def write(self, items: list[dict], sid: str | None = None) -> int:
        """Adds lines to the current call's file. A line for an earlier call is dropped. Returns how many were kept."""
        with self.lock:
            if self.path is None or self.full or (sid is not None and sid != self.sid) or not items:
                return 0
            kept = len(items)
            if self.header:
                items, self.header = [self.header, *items], None
            stamp, lines = round(time.time(), 3), []
            for item in items:
                line = json.dumps({**item, "logged_at": stamp}, ensure_ascii=False, default=str)
                if len(line) > LARGEST_LINE:
                    line = json.dumps(dict(type=str(item.get("type"))[:40], logged_at=stamp, note="too large to keep"))
                lines.append(line)
            text = "".join(line + "\n" for line in lines)
            if self.size + len(text) > LARGEST_FILE:
                text, self.full = json.dumps(dict(type="log_full", logged_at=stamp)) + "\n", True
            with self.path.open("a", encoding="utf-8") as file:
                file.write(text)
            self.size += len(text)
            return 0 if self.full else kept
