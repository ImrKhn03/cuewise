"""Line-oriented worker for hosts that are not written in Python (e.g. a Node.js voice engine).

    python -m cuewise.worker [MODEL]          # MODEL: a registered name or an .onnx path; default from CUEWISE_MODEL

Protocol (one JSON object per line):
    <- {"ready": true, "model": "...", "heads": [...], "hears_agent": false} once, after loading
    -> {"audio": "<base64 PCM16 mono 16 kHz, at most 8 s>", "agent_speaking": false}
       set "vad_only": true for a microphone activity score on a rolling 1.28 s buffer
       optional, for a model that hears the agent: "agent_audio": "<what the agent said over the same stretch,
       same format, ending at the same moment>"; "silence_ms": how long the caller has been silent by now
    <- {"probability": 0.91, "action": "end_turn", "cue": {...}, "inference_ms": 48.1}
    <- {"error": true}                                                      for an invalid request
Set CUEWISE_PAUSE_MODEL and send "quick_pause": true for the two pause scores only.
Agent-speaking requests always use the full model. Optional languages are a shortlist
of codes, names or locale tags. No audio is logged or written anywhere.
The Node client uses --pcm-frames for a JSON line with mic_bytes and agent_bytes
followed immediately by the two PCM buffers. Responses always use JSON lines.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Lock, Thread

from .runtime import WINDOW, Cuewise
from .policy import Policy
from .languages import aliases

MAX_BYTES = WINDOW * 2


def pcm_frames(stream):
    """Read one complete request before dispatch. Abort on broken framing to keep channels aligned."""
    while header := stream.readline(4096):
        if not header.endswith(b"\n"):
            raise ValueError("invalid PCM header")
        try:
            request = json.loads(header)
            mic, agent = request["mic_bytes"], request["agent_bytes"]
        except (ValueError, KeyError, TypeError):
            raise ValueError("invalid PCM header") from None
        closing = request.get("stream_op") == "close" and agent == 0
        if (not mic and not closing) or any(type(n) is not int or n < 0 or n > MAX_BYTES or n % 2 for n in (mic, agent)):
            raise ValueError("invalid PCM channel size")
        data = stream.read(mic + agent)
        if len(data) != mic + agent:
            raise ValueError("truncated PCM frame")
        yield request, data[:mic], data[mic:] if agent else None


class _Streams:
    """Bounded, isolated call state. Clients await one result before sending the next packet."""
    def __init__(self, model):
        self.model = model
        self.lock = Lock()
        self.sessions = {}
        self.busy = set()

    def process(self, request, mic, agent):
        key, op = request["stream_id"], request["stream_op"]
        if type(key) is not int or key < 1 or op not in ("prime", "push", "close"):
            raise ValueError("invalid stream")
        with self.lock:
            if key in self.busy:
                raise ValueError("await the previous packet")
            if op == "close":
                stream = self.sessions.pop(key, None)
                if stream:
                    stream[0].reset()
                return {"closed": True}
            seq = request["sequence"]
            if type(seq) is not int or seq < 0:
                raise ValueError("invalid sequence")
            stream, next_seq = self.sessions.get(key, (None, 0))
            if seq != next_seq or (seq and op == "prime"):
                raise ValueError("out of sequence")
            if stream is None:
                if len(self.sessions) >= 256:
                    raise ValueError("too many open calls")
                stream = self.model.live(languages=request.get("languages"), reads=request.get("reads", (500, 800)),
                                         turn_profile=request.get("turn_profile"),
                                         detector=request.get("detector", "adaptive"))
                self.sessions[key] = (stream, 0)
            self.busy.add(key)
        try:
            if op == "prime":
                stream.prime(mic, agent)
                response = {"primed": True}
            else:
                response = {"events": stream.push(mic, agent, agent_speaking=request.get("agent_speaking", False))}
        except Exception:
            with self.lock:
                self.sessions.pop(key, None)
                self.busy.remove(key)
            raise
        with self.lock:
            self.sessions[key] = (stream, seq+1)
            self.busy.remove(key)
        return response


def _policy(name, fallback=None):
    raw = os.environ.get(name)
    if not raw:
        return fallback
    return Policy(**json.loads(raw)) if raw.lstrip().startswith("{") else raw


def serve(model: str, lines=sys.stdin, out=sys.stdout) -> None:
    policy = _policy("CUEWISE_POLICY")
    threads = int(os.environ.get("CUEWISE_THREADS", "1"))
    if threads < 1:
        raise ValueError("expected a positive thread count")
    parallel = int(os.environ.get("CUEWISE_PARALLEL", "1"))
    if not 1 <= parallel <= 8:
        raise ValueError("expected between one and eight simultaneous requests")
    cw = Cuewise.load(model, policy=policy, threads=threads)
    streams = _Streams(cw)
    pause_path = os.environ.get("CUEWISE_PAUSE_MODEL")
    endpoint = Cuewise.load(pause_path, policy=_policy("CUEWISE_PAUSE_POLICY", policy)) if pause_path else None
    if endpoint and not {"end_of_turn", "will_continue"}.issubset(endpoint.heads):
        raise ValueError("expected a Cuewise pause model")
    ready = {"ready": True, "model": cw.name, "heads": list(cw.heads), "hears_agent": cw.hears_agent,
             "skills": list(cw.skills), "languages": list(cw.languages), "threads": threads,
             "language_aliases": aliases(cw.languages), "live_playback": cw._room_weights is not None,
             "turn_profiles": list(cw.turn_profiles),
             "barge_in_threshold": cw.policy.barge_in_threshold, "parallel": parallel}
    if endpoint:
        ready["pause_model"] = endpoint.name
    print(json.dumps(ready), file=out, flush=True)
    def predict(line):
        try:
            if isinstance(line, tuple):
                request, raw, agent = line
                if "stream_op" in request:
                    return json.dumps(streams.process(request, raw, agent), allow_nan=False)
            else:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("expected an object")
                raw = base64.b64decode(request["audio"], validate=True)
                if not raw or len(raw) > MAX_BYTES or len(raw) % 2:
                    raise ValueError("invalid PCM window")
                agent = request.get("agent_audio")
                if agent is not None:
                    agent = base64.b64decode(agent, validate=True)
                    if len(agent) > MAX_BYTES or len(agent) % 2:
                        raise ValueError("invalid agent PCM window")
            if request.get("vad_only") is True:
                from .vad import playback_match
                if agent is not None and len(agent) != len(raw):
                    raise ValueError("align the two channels")
                mic = cw.voice_activity(raw)
                match = agent is not None and mic >= .35 and playback_match(
                    raw, agent, room_guard=request.get("room_guard") is True)
                return json.dumps({"microphone_probability":mic, "playback_match":match,
                                   "probability":0. if match else mic}, allow_nan=False)
            speaking = request.get("agent_speaking", False)
            if type(speaking) is not bool:
                raise ValueError("agent_speaking must be boolean")
            selected = endpoint if endpoint and request.get("quick_pause") and not speaking else cw
            cue = selected.predict(raw, 16_000, agent_speaking=speaking, agent_audio=agent or None,
                                   silence_ms=float(request.get("silence_ms", 0.0)),
                                   overlap_ms=request.get("overlap_ms"),
                                   languages=request.get("languages") if selected is cw else None,
                                   turn_profile=request.get("turn_profile") if selected is cw else None,
                                   raw_echo_when_silent=request.get("raw_echo_when_silent") is not False)
            return json.dumps({"probability": cue.end_of_turn, "action": cue.action, "cue": cue.as_dict(),
                               "inference_ms": cue.inference_ms}, allow_nan=False)
        except (ValueError, KeyError, TypeError, binascii.Error, json.JSONDecodeError):
            return '{"error":true}'

    if parallel == 1:
        for line in lines:
            print(predict(line), file=out, flush=True)
        return

    # Concurrent requests share the same read-only ONNX session. A single writer
    # preserves request order even if a short job finishes before an earlier job.
    ordered = Queue(maxsize=8)

    def write_results():
        while (future := ordered.get()) is not None:
            try:
                answer = future.result()
            except Exception:
                answer = '{"error":true}'
            print(answer, file=out, flush=True)

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        writer = Thread(target=write_results, daemon=True)
        writer.start()
        try:
            for line in lines:
                ordered.put(pool.submit(predict, line))
        finally:
            ordered.put(None)
            writer.join()


if __name__ == "__main__":
    frames = pcm_frames(sys.stdin.buffer) if sys.argv[2:] == ["--pcm-frames"] else sys.stdin
    serve(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CUEWISE_MODEL", "smart-turn-v3.2"), frames)
