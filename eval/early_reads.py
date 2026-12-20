"""Replay interruption trials through the live client and record every read, with or without a 300 ms read.

Training trials come from eval/live_anchors.py and development trials from
eval/live_dev.py. Each is pushed packet by packet through the same streaming
client as eval/paired_device.py, on the probe copy of the latest Full file.
Reads never stop playback here; model.early_read scores the first stop.

PYTHONPATH=training:python:eval .venv-train/bin/python eval/early_reads.py device --reads 2
"""
import argparse
import contextlib
import json
import time

import numpy as np
import onnxruntime as ort

from cuewise import Cuewise, _intent, _streaming, runtime
import live_anchors as LA
from live_dev import cases as development
from model import early_read as E
from model.integrity import sha

ANCHORS = tuple(LA.SIZE)
DEVELOPMENT = ("device", "synthetic", "partner", "dry", "double", "pure", "echo")
CODE = [__file__, E.__file__, runtime.__file__, _streaming.__file__, _intent.__file__,
        "python/cuewise/live.py", "python/cuewise/cue.py", "python/cuewise/_acoustics.py",
        "eval/live_cases.py", "eval/live_dev.py", "eval/live_anchors.py"]


class Clock(_streaming.Clock):
    """The live onset clock with reads at 300, 500 and 800 ms. A stop is applied offline."""

    def __init__(self, reads):
        self.reads = reads
        self.samples = 0
        self.reset()

    def stop(self):
        pass


@contextlib.contextmanager
def last(ms):
    """Give the 500 ms feature path only the caller's last `ms` of filtered audio."""
    original = _intent.residual

    def residual(audio, agent):
        clean = original(audio, agent)[-ms*16:]
        return np.concatenate([np.zeros(8000 - len(clean), clean.dtype), clean])
    _intent.residual = residual
    try:
        yield
    finally:
        _intent.residual = original


def recorder(model, rows):
    def predict(pcm, reference, ms, history, languages=None, turn_profile=None):
        started = time.perf_counter()
        audio, agent = runtime.to_float(pcm), runtime.to_float(reference)
        with last(ms) if ms == 300 else contextlib.nullcontext():
            values = model._run(audio, agent, timed_overlap=ms in (300, 500), late_overlap=ms == 800,
                                live_history=history, turn_profile=turn_profile)
        probabilities, about = model._read(values, languages)
        cue = model._decision(probabilities, about, agent, True, 0., True, started)
        rows.append((ms, probabilities["barge_in"], probabilities.get("echo", np.nan),
                     not np.any(agent[-runtime.WINDOW:]), np.asarray(values[E.FEATURES], np.float32).reshape(-1)))
        return cue
    model._predict_live = predict


def trials(name):
    if name in ANCHORS:
        for r in LA.source(name):
            ex = LA.trial(r)
            yield ex, int(ex.call, 16) % 5 == 0
    else:
        for ex in development(name):
            yield ex, False


def replay(model, rows, ex, reads):
    stream = model.live()
    if reads != (500, 800):
        stream.clock = Clock(reads)
    if ex.warm:
        stream.prime(ex.mic[:2*ex.warm], ex.ref[:2*ex.warm])
    start = len(rows)
    events = []
    for x, ref in ex.packets():
        events.extend(r for r in stream.push(x, ref, agent_speaking=True) if "read_ms" in r)
    if len(rows) - start != len(events) or any(e["read_ms"] != r[0] for e, r in zip(events, rows[start:])):
        raise ValueError("reads and records disagree")
    return events


def capture(name, reads):
    ort.set_default_logger_severity(3)
    out = E.OUT / f"{name}-{len(reads)}.npz"
    if out.exists():
        raise FileExistsError(out)
    model = Cuewise.load(E.PROBE, threads=4)
    rows, table, info = [], [], []
    recorder(model, rows)
    began = time.time()
    for i, (ex, held) in enumerate(trials(name)):
        events = replay(model, rows, ex, reads)
        label = None if ex.onset is None else ex.onset / 16
        info.append((ex.key, ex.source, ex.target, held, np.nan if label is None else label))
        for e in events:
            table.append((i, e["read_ms"], e["at_ms"] - (label or 0.), e["onset_ms"] - (label or 0.),
                          e["action"] == "interrupt"))
        if (i + 1) % 250 == 0:
            print(name, i + 1, len(table), round(time.time() - began, 1), flush=True)
    case, ms, at, onset, acted = map(np.asarray, zip(*table))
    _, barge, echo, silent, features = zip(*rows)
    keys, sources, targets, held, labels = zip(*info)
    known = np.asarray(labels)
    at[np.isnan(known[case])] = np.nan
    onset[np.isnan(known[case])] = np.nan
    with out.open("xb") as f:
        np.savez_compressed(f, case=case.astype(np.int32), ms=ms.astype(np.int16), at=at.astype("f"),
                            onset=onset.astype("f"), acted=acted, barge=np.asarray(barge, "f"),
                            echo=np.asarray(echo, "f"), silent=np.asarray(silent), features=np.stack(features),
                            key=np.asarray(keys), source=np.asarray(sources), target=np.asarray(targets),
                            held=np.asarray(held))
    meta = dict(set=name, reads=list(reads), probe=sha(E.PROBE), parent=E.PARENT_SHA, data=sha(out),
                code={p: sha(p) for p in CODE}, cases=len(info), records=len(table),
                barge_threshold=model.policy.barge_threshold, echo_threshold=model.policy.echo_threshold,
                seconds=round(time.time() - began, 1))
    with out.with_suffix(".json").open("x") as f:
        json.dump(meta, f, indent=2)
    print(meta, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+", choices=ANCHORS + DEVELOPMENT)
    parser.add_argument("--reads", type=int, choices=(2, 3), required=True)
    args = parser.parse_args()
    for name in args.sets:
        capture(name, E.READS if args.reads == 3 else (500, 800))


if __name__ == "__main__":
    main()
