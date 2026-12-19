"""Pipe the same 128 validation PCM16 windows to js/latency.mjs. Never store or log audio."""
import base64
import hashlib
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

from model.record_reads import FIT, select

if sys.stdout.isatty():
    raise SystemExit("pipe directly to node js/latency.mjs")
root = Path("training/data")
rows = [row for name in FIT for row in select(root / "manifests" / name / "val.jsonl")]
rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).digest())
for row in [rows[0]] * 3 + rows[:128]:
    path = next(root / row[k] for k in ("ihm_path", "ihm_source", "audio_path")
                if row.get(k) and (root / row[k]).is_file())
    stop = round(row["decision_time"] * 16000) + 3200
    clip, rate = sf.read(path, start=max(0, stop - 128000), stop=stop, dtype="int16")
    if rate != 16000 or clip.ndim != 1:
        raise ValueError("expected 16 kHz mono")
    pcm = np.pad(clip, (max(0, 128000 - stop), max(0, min(stop, 128000) - len(clip))))
    print(base64.b64encode(pcm.astype("<i2", copy=False).tobytes()).decode())
