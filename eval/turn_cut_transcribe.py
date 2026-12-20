"""Transcribe the caller's own track around every development cut-in, for the historical hold, the no-hold default and
one-read Smart Turn, so mid-clause cut-offs can be told from replies after a finished thought.

Whisper base runs locally from training/data/outside/whisper-base (weights, config and tokenizer, see SHA256SUMS).
Each window runs from 4 s before the pause to 2.5 s after the caller resumes, so punctuation sees what came next.
eval/turn_cut_real.py sorts the words.
Times are on the nominal read clock of eval/turn_cut_audit.py.

    .venv-train/bin/python -I eval/turn_cut_transcribe.py open_yap
"""
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "training"), str(REPO / "python"), str(REPO / "eval")]

import numpy as np
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise
from model import turn_finish as F
from model.integrity import sha
import turn_errors as E
import turn_hold as H

WHISPER = REPO / "training" / "data" / "outside" / "whisper-base"
BEFORE_S, AFTER_S = 4.0, 2.5


def transcriber():
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
    torch.set_num_threads(4)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER, local_files_only=True)
    processor = WhisperProcessor.from_pretrained(WHISPER, local_files_only=True)
    return pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                    feature_extractor=processor.feature_extractor, device="cpu")


def transcribe(asr, path, start, pause):
    info = sf.info(path)
    if info.samplerate != 16000 or info.channels != 1:
        raise ValueError("expected mono 16 kHz")
    first = max(0, round((start - BEFORE_S) * 16000))
    last = min(info.frames, round((start + pause + AFTER_S) * 16000))
    audio, _ = sf.read(path, start=first, stop=last, dtype="float32")
    out = asr(audio, return_timestamps="word", generate_kwargs=dict(language="en", task="transcribe"))
    offset = first / 16000
    return [dict(word=c["text"].strip(), start=round(offset + c["timestamp"][0], 3),
                 end=round(offset + (c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0]), 3))
            for c in out["chunks"] if c["text"].strip()]


def main(sets):
    ort.set_default_logger_severity(3)
    current = Cuewise.load(H.P.PARENT).policy
    historical = replace(current, max_hold_ms=1500)
    if current.max_hold_ms or current.timeout_ms != 1500:
        raise ValueError("unexpected current policy")
    asr = transcriber()
    for n in sets:
        began = time.time()
        d = H.data(F.OUT.parent / "reads", E.ROOT, n)
        rows = H.P.select(E.ROOT / "manifests" / n / "val.jsonl")
        deadlines = dict(historical=H.at_reads(d.scores, historical), no_hold=H.at_reads(d.scores, current),
                         smart_turn=np.where(d.scores[:, 0, -1] > .5, 200., 1500.))
        cuts = {k: (~d.end) & (v / 1000 < d.pause) for k, v in deadlines.items()}
        cases = []
        for i in np.flatnonzero(np.logical_or.reduce(list(cuts.values()))):
            row = rows[i]
            path = E.ROOT / next(row[k] for k in ("ihm_path", "ihm_source", "audio_path") if row.get(k))
            case = dict(session=row["session"], speaker=row["speaker"], start_s=float(row["decision_time"]),
                        pause_ms=round(float(d.pause[i]) * 1000),
                        cut={k: bool(v[i]) for k, v in cuts.items()},
                        gap_ms={k: round(float(d.pause[i]) * 1000 - float(v[i]), 1) for k, v in deadlines.items() if cuts[k][i]})
            case["words"] = transcribe(asr, path, case["start_s"], float(d.pause[i]))
            cases.append(case)
        report = dict(code=sha(Path(__file__)), whisper=sha(WHISPER / "model.safetensors"), set=n,
                      counts={k: int(v.sum()) for k, v in cuts.items()}, cases=cases, seconds=round(time.time() - began, 1))
        with (F.OUT / f"cut-transcripts-{n}.json").open("x") as f:
            json.dump(report, f, indent=1)
        print(n, report["counts"], "transcribed", len(cases), report["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(H.P.FIT))
