"""Turn models as Pipecat runs them, on recorded callers.

    .venv-pipecat/bin/python eval/pipecat_run.py --streams streams.jsonl --out run.json \
        --model "Smart Turn=smart-turn" --model "Cuewise=runs/release-v0.8/cuewise-v0.8.int8.onnx"

Each stream is a recording of one caller: a whole call track, or one turn. Its audio goes, 20 ms at a time, through
Pipecat's own voice activity detector (Silero with Pipecat's default settings) and Pipecat's
`TurnAnalyzerUserTurnStopStrategy` with the turn model deciding (`wait_for_transcript=False`), in the order Pipecat's
`VADProcessor` delivers them: the audio, then what the detector made of it. When the strategy ends the caller's turn,
the stream goes on as a Pipecat agent would: the strategy is told the turn stopped, and the next speech starts a new
turn. No speech-to-text, language model or speech synthesis is in the loop: what is measured is when Pipecat would
hand the turn to the agent, which is the part a turn model decides.

Recordings run faster than real time. Pipecat's Smart Turn base class stamps audio with the wall clock to find where
the caller's speech began; here it reads the audio's own time instead, so the result is the one a live call gives.

A line of the streams file:

    {"id": "...", "session": "...", "group": "perit", "audio": "path.flac", "spans": [{"start": 6.3, "end": 7.3, "label": "hold"}, ...]}

`audio` is a 16 kHz mono file (FLAC or WAV), or an int16 `.npy` with `first` and `samples` naming a stretch of it.
`spans` are the caller's labelled silences, in seconds: `hold` (they went on speaking) or `eot` (their turn was over).

Scoring. A reply during a `hold` silence, or within 0.25 s of its end, cut in on the caller. A reply during an `eot`
silence came that long after they finished, the model's own computing time included; a turn end with no reply before
the caller's next speech counts as the whole silence. Replies outside every labelled silence are counted apart.

A model: `smart-turn` is Pipecat's own analyzer with the Smart Turn weights Pipecat ships. Anything else is a Cuewise
model file run by `cuewise.integrations.pipecat.CuewiseTurnAnalyzer` with the file's own reply settings, optionally
followed by other ones: `file.onnx;end_of_turn_threshold=0.6;silence_slope=0.3;vad_stop_secs=0`.
"""
from __future__ import annotations

import argparse
import asyncio
import bisect
import copy
import hashlib
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

RATE = 16_000
CHUNK = 320            # 20 ms: the audio a Pipecat transport delivers at a time
SLACK_S = 0.25         # a reply this soon after the caller resumed still landed on their speech
CLOCK_START = 1000.0   # the audio clock never reads 0, which Pipecat's analyzer takes for "no speech yet"
POLICY_SETTINGS = ("end_of_turn_threshold", "silence_slope", "hold_threshold", "max_hold_ms")


@dataclass(frozen=True)
class Stop:
    at: float                  # seconds into the stream when the caller's turn was ended, computing time included
    by: str                    # "model": the turn model's answer at a pause; "silence": the silence outlasted the limit
    inference_ms: float = 0.0


def score(spans: list[dict], stops: list[Stop]) -> tuple[list[dict], int]:
    """One row per labelled silence, and how many stops fell outside all of them. A silence gets the first stop
    that follows its start, if that stop came before the caller had been speaking again for `SLACK_S`."""
    spans = sorted(spans, key=lambda s: s["start"])
    starts = [s["start"] for s in spans]
    first: dict[int, Stop] = {}
    outside = 0
    for stop in sorted(stops, key=lambda s: s.at):
        index = bisect.bisect_left(starts, stop.at) - 1
        if index >= 0 and stop.at <= spans[index]["end"] + SLACK_S:
            first.setdefault(index, stop)
        else:
            outside += 1
    rows = []
    for index, span in enumerate(spans):
        stop = first.get(index)
        rows.append({"label": span["label"], "length_s": round(span["end"] - span["start"], 3), "replied": stop is not None,
                     "after_s": None if stop is None else round(stop.at - span["start"], 3), "by": None if stop is None else stop.by})
    return rows, outside


def summary(rows: list[dict]) -> dict:
    """Cut-ins over the mid-turn silences and reply delay over the turn ends of `rows` (each with its stream's id)."""
    holds = [r for r in rows if r["label"] == "hold"]
    ends = [r for r in rows if r["label"] == "eot"]
    delays = np.array([r["after_s"] if r["replied"] else r["length_s"] for r in ends], dtype=float)
    out = {"mid_turn_silences": len(holds), "cut_in_rate": float(np.mean([r["replied"] for r in holds])) if holds else None,
           "turn_ends": len(ends)}
    if len(delays):
        out.update(mean_reply_s=float(delays.mean()), median_reply_s=float(np.median(delays)), p90_reply_s=float(np.percentile(delays, 90)),
                   replied_within_half_second=float((delays <= 0.5).mean()), turn_ends_never_replied=float(np.mean([not r["replied"] for r in ends])),
                   replies_by_the_model=float(np.mean([r["by"] == "model" for r in ends])))
    turns: dict[str, list[dict]] = {}
    for r in rows:
        turns.setdefault(r["stream"], []).append(r)
    single = [t for t in turns.values() if sum(r["label"] == "eot" for r in t) == 1 and t[-1]["label"] == "eot"]
    if single and len(single) == len(turns):   # every stream is one turn: how many turns were broken before their end
        out["turns"] = len(single)
        out["turns_broken_rate"] = float(np.mean([any(r["replied"] for r in t if r["label"] == "hold") for t in single]))
    return out


def differences(rows: list[dict], base: list[dict], resamples: int = 1000, seed: int = 20261213) -> dict:
    """This model minus the base model, with 95% intervals from resampling sessions (rows are in the same order)."""
    sessions: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        sessions.setdefault(r["session"], []).append(i)
    keys, rng = list(sessions), np.random.default_rng(seed)

    def gap(index: np.ndarray) -> tuple[float, float]:
        a, b = summary([rows[i] for i in index]), summary([base[i] for i in index])
        return (a["cut_in_rate"] or 0.0) - (b["cut_in_rate"] or 0.0), a.get("mean_reply_s", 0.0) - b.get("mean_reply_s", 0.0)

    point = gap(np.arange(len(rows)))
    draws = np.array([gap(np.concatenate([sessions[keys[j]] for j in rng.integers(0, len(keys), len(keys))])) for _ in range(resamples)])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {"cut_in_rate": point[0], "cut_in_rate_ci95": [float(low[0]), float(high[0])],
            "mean_reply_s": point[1], "mean_reply_s_ci95": [float(low[1]), float(high[1])], "sessions": len(keys)}


def load_audio(item: dict, root: Path) -> np.ndarray:
    path = root / item["audio"]
    if path.suffix == ".npy":
        first = int(item.get("first", 0))
        return np.asarray(np.load(path, mmap_mode="r")[first:first + int(item["samples"])], dtype=np.int16)
    import soundfile
    audio, rate = soundfile.read(str(path), dtype="int16", always_2d=True)
    if rate != RATE:
        raise ValueError(f"{path}: {rate} Hz audio, the run needs {RATE} Hz")
    return np.ascontiguousarray(audio[:, 0])


class AudioClock:
    """Stands in for the `time` module inside Pipecat's Smart Turn base class: `monotonic` is the audio's own time."""

    def __init__(self) -> None:
        self.now = CLOCK_START

    def monotonic(self) -> float:
        return self.now

    def perf_counter(self) -> float:
        return time.perf_counter()


def use_audio_clock() -> AudioClock:
    from pipecat.audio.turn.smart_turn import base_smart_turn
    clock = AudioClock()
    base_smart_turn.time = clock
    return clock


async def voice_events(audio: np.ndarray) -> dict[int, str]:
    """What Pipecat's voice activity detector reports for a stream: chunk index -> "start" or "stop". The states
    are turned into events as Pipecat's `VADController` does."""
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams, VADState
    detector = SileroVADAnalyzer(params=VADParams())
    detector.set_sample_rate(RATE)
    state, events = VADState.QUIET, {}
    for index in range(len(audio) // CHUNK):
        new = await detector.analyze_audio(audio[index * CHUNK:(index + 1) * CHUNK].tobytes())
        if new != state and new in (VADState.SPEAKING, VADState.QUIET):
            events[index] = "start" if new == VADState.SPEAKING else "stop"
            state = new
    await detector.cleanup()
    return events


async def run_stream(analyzer, audio: np.ndarray, events: dict[int, str], clock: AudioClock, vad_secs: tuple[float, float] = (0.2, 0.2)) -> list[Stop]:
    """Play one stream to Pipecat's stop strategy around `analyzer`; returns every time it ended the caller's turn."""
    from pipecat.clocks.system_clock import SystemClock
    from pipecat.frames.frames import InputAudioRawFrame, MetricsFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame
    from pipecat.processors.frame_processor import FrameProcessorSetup
    from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import TurnAnalyzerUserTurnStopStrategy
    from pipecat.utils.asyncio.task_manager import TaskManager

    analyzer.clear()
    strategy = TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer, wait_for_transcript=False)
    await strategy.setup(FrameProcessorSetup(clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=None, audio_in_sample_rate=RATE))
    seen: dict = {}

    @strategy.event_handler("on_user_turn_stopped")
    async def stopped(_strategy, _params):
        seen["stopped"] = True

    @strategy.event_handler("on_push_frame")
    async def pushed(_strategy, frame, _direction):
        if isinstance(frame, MetricsFrame) and frame.data:
            seen["inference_ms"] = float(getattr(frame.data[0], "e2e_processing_time_ms", 0.0) or 0.0)

    stops: list[Stop] = []
    in_turn = False
    remembered = getattr(getattr(analyzer, "cuewise", None), "read_ms", None)   # set by `remembering`

    async def close_turn(index: int, by: str) -> None:
        nonlocal in_turn
        waited = max(seen.get("inference_ms", 0.0), remembered["last"] if remembered else 0.0) if by == "model" else 0.0
        stops.append(Stop(round((index + 1) * CHUNK / RATE + waited / 1000, 4), by, round(waited, 2)))
        await strategy.handle_user_turn_stopped()   # as the turn controller does when a turn ends
        in_turn = False

    for index in range(len(audio) // CHUNK):
        clock.now = CLOCK_START + (index + 1) * CHUNK / RATE
        seen.clear()
        await strategy.process_frame(InputAudioRawFrame(audio=audio[index * CHUNK:(index + 1) * CHUNK].tobytes(), sample_rate=RATE, num_channels=1))
        if seen.get("stopped"):
            await close_turn(index, "silence")
        event = events.get(index)
        if event == "start":
            if not in_turn:
                await strategy.handle_user_turn_started()
                in_turn = True
            await strategy.process_frame(VADUserStartedSpeakingFrame(start_secs=vad_secs[0]))
        elif event == "stop":
            seen.clear()
            await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=vad_secs[1]))
            if seen.get("stopped"):
                await close_turn(index, "model")
    await strategy.cleanup()
    return stops


def remembering(cuewise) -> None:
    """Make a loaded model compute each stretch of audio once, however many settings read it. `read_ms` keeps how
    long the read took when it was computed, so a remembered read still costs its time in the score."""
    run, known, spent = cuewise._run, {}, {"last": 0.0}

    def cached(audio16k, agent16k=None):
        key = hashlib.blake2b(np.ascontiguousarray(audio16k).tobytes(), digest_size=16).digest()
        if key not in known:
            began = time.perf_counter()
            values = run(audio16k, agent16k)
            known[key] = (values, (time.perf_counter() - began) * 1000)
        values, spent["last"] = known[key]
        return values

    cuewise._run, cuewise.read_ms = cached, spent


def analyzers(specs: dict[str, str]) -> dict:
    """Name -> a Pipecat turn analyzer. Cuewise settings of one model file share the loaded file and its reads."""
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
    from cuewise import Cuewise
    from cuewise.integrations.pipecat import CuewiseTurnAnalyzer

    loaded: dict[str, Cuewise] = {}
    out = {}
    for name, spec in specs.items():
        if spec == "smart-turn":
            out[name] = LocalSmartTurnAnalyzerV3()
        else:
            path, *settings = spec.split(";")
            if path not in loaded:
                loaded[path] = Cuewise.load(path, one_read=True)   # as the Pipecat integration loads it
                remembering(loaded[path])
            values = {key: float(value) for key, value in (s.split("=") for s in settings)}
            unknown = set(values) - set(POLICY_SETTINGS) - {"vad_stop_secs"}
            if unknown:
                raise ValueError(f"{name}: unknown settings {sorted(unknown)}")
            model = copy.copy(loaded[path])
            model.policy = replace(model.policy, **{k: (int(v) if k == "max_hold_ms" else v) for k, v in values.items() if k in POLICY_SETTINGS})
            extra = {"vad_stop_secs": values["vad_stop_secs"]} if "vad_stop_secs" in values else {}
            out[name] = CuewiseTurnAnalyzer(cuewise=model, **extra)
        out[name].set_sample_rate(RATE)
    return out


async def run(items: list[dict], specs: dict[str, str], root: Path, pad_s: float = 0.0, progress: bool = True) -> dict:
    clock = use_audio_clock()
    models = analyzers(specs)
    rows: dict[str, list[dict]] = {name: [] for name in models}
    outside = {name: 0 for name in models}
    began = time.time()
    for number, item in enumerate(items, 1):
        audio = load_audio(item, root)
        if pad_s:
            audio = np.concatenate([audio, np.zeros(int(pad_s * RATE), np.int16)])
        events = await voice_events(audio)
        end = len(audio) / RATE
        spans = [{**s, "end": min(s["end"] + (pad_s if s is item["spans"][-1] and s["label"] == "eot" else 0.0), end)} for s in item["spans"]]
        for name, analyzer in models.items():
            scored, missed = score(spans, await run_stream(analyzer, audio, events, clock))
            outside[name] += missed
            rows[name].extend({**r, "stream": item["id"], "session": item.get("session", item["id"]), "group": item.get("group", "")} for r in scored)
        if progress and (len(items) <= 100 or number % 50 == 0 or number == len(items)):
            print(f"{number}/{len(items)} streams, {time.time() - began:.0f} s", flush=True)
    return {"rows": rows, "outside": outside}


def report(result: dict, specs: dict[str, str], base: str | None) -> dict:
    out = {"models": {}}
    for name, rows in result["rows"].items():
        groups = sorted({r["group"] for r in rows})
        entry = {"spec": specs[name], "stops_outside_labelled_silences": result["outside"][name], "all": summary(rows),
                 "by_group": {g: summary([r for r in rows if r["group"] == g]) for g in groups}}
        if base and name != base:
            entry["minus_" + base] = differences(rows, result["rows"][base])
        out["models"][name] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--streams", required=True, type=Path, help="JSON lines, one recording of a caller each")
    parser.add_argument("--audio-dir", default=".", type=Path, help="what the streams' audio paths are relative to")
    parser.add_argument("--model", action="append", required=True, help="NAME=smart-turn or NAME=file.onnx[;setting=value...]")
    parser.add_argument("--base", default=None, help="name of the model the others are compared with")
    parser.add_argument("--pad-s", type=float, default=0.0, help="silence added after each stream (for single-turn clips that end early)")
    parser.add_argument("--limit", type=int, default=None, help="only the first streams")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    specs = dict(m.split("=", 1) for m in args.model)
    from loguru import logger                      # Pipecat logs every read at DEBUG: keep warnings only
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    items = [json.loads(line) for line in args.streams.read_text().splitlines() if line.strip()][:args.limit]
    result = asyncio.run(run(items, specs, args.audio_dir, args.pad_s))
    out = report(result, specs, args.base)
    out["streams"], out["pad_s"] = len(items), args.pad_s
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    args.out.with_suffix(".rows.json").write_text(json.dumps(result["rows"]))
    for name, entry in out["models"].items():
        s = entry["all"]
        print(f"{name:<34} cuts in on {s['cut_in_rate']:.1%} of {s['mid_turn_silences']} mid-turn silences; replies {s['mean_reply_s']:.3f} s after "
              f"{s['turn_ends']} turn ends (median {s['median_reply_s']:.2f} s, 90th pct {s['p90_reply_s']:.2f} s)")
        for group, g in entry["by_group"].items():
            if len(entry["by_group"]) > 1 and g["cut_in_rate"] is not None and "mean_reply_s" in g:
                print(f"      {group:<18} cuts in {g['cut_in_rate']:.1%}, replies after {g['mean_reply_s']:.3f} s")


if __name__ == "__main__":
    main()
