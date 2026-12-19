"""Verify the locked Pause candidate via actual runtime decisions on confirmation audio."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from cuewise import Cuewise, runtime
from model.record_reads import CHECK, READS
from model.repeated import load, describe, simulate
from model.integrity import sha


def check(folder, root, narrow=False):
    data, rows = load(folder, root, CHECK)
    fit = json.loads((folder / "fit.json").read_text())
    if narrow:
        graph = folder / "narrow1024" / "pause.int8.onnx"
        manifest = json.loads((graph.parent / "all-calls.json").read_text())
        digest = manifest["sha256"]["narrow"]
    else:
        graph = folder / "selected" / "pause-copy.onnx"
        manifest = json.loads((graph.parent / "report.json").read_text())
        digest = manifest["pause"]["verification"]["sha256"]
    if sha(graph) != digest:
        raise ValueError("graph changed")
    cw = Cuewise.load(graph, threads=1)
    expected = simulate(data, "fast", fit["choices"]["fast"]["current" if narrow else "copy"])
    times = []
    for row in rows:
        path = next(root / row[k] for k in ("ihm_path", "ihm_source", "audio_path")
                    if row.get(k) and (root / row[k]).is_file())
        end = round(row["decision_time"] * 16000)
        start = max(0, end + READS[0] * 16 - runtime.WINDOW)
        stop = end + READS[-1] * 16
        audio, rate = sf.read(path, start=start, stop=stop, dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError("expected mono 16 kHz")
        audio = np.pad(audio, (0, stop - start - len(audio)))
        at = 1500
        for now in READS:
            if at <= now or row.get("pause_s") is not None and row["pause_s"] <= now / 1000:
                break
            cue = cw.predict(audio[:end + now * 16 - start], silence_ms=now)
            at = now if cue.action == "end_turn" else cue.reply_after_ms
        times.append(at)
    at = np.array(times)
    result = dict(sha256=sha(graph), pauses=len(times), timer_mismatches=int(np.sum(at != expected)),
                  measured=describe(data, at), simulated=describe(data, expected))
    if narrow:
        from model.repeated import paired
        result.update(parent=result.pop("simulated"), timer_changes=result.pop("timer_mismatches"),
                      intervals=paired(data, at, expected))
    print(result)
    with (folder / ("narrow1024/repeated.json" if narrow else "direct.json")).open("x") as f:
        json.dump(result, f, indent=2)
    if not narrow and result["timer_mismatches"]:
        raise ValueError("investigate mismatches before use")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--narrow", action="store_true", help="compare the compressed graph against its parent")
    parser.add_argument("--root", type=Path, default=Path("training/data"))
    check(**vars(parser.parse_args()))
