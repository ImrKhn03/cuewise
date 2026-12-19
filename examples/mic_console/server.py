"""Local microphone test console for Cuewise models. It serves one page on this computer only.

    .venv-train/bin/python examples/mic_console/server.py       # then open http://localhost:8787

The page sends 32 ms packets of microphone audio to this process, which runs the real runtime and answers with
its events. Audio is processed in memory and never written to disk. It stays on this computer unless the page's
agent mode is on: then each caller turn goes to ElevenLabs and its text to Gemini or OpenAI, with the keys the
user gave (see agent.py).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "python")]

from agent import Agent  # noqa: E402
from console_session import (DETECTORS, OVERLAP_READS, PACKET, PAUSE_READS, ConsoleSession,  # noqa: E402
                             make_detector)
from journal import Journal, entries  # noqa: E402
from models_found import ModelFile, discover, version_of  # noqa: E402,F401
from providers import ProviderError  # noqa: E402

SCRIPTS = ("app.js", "core.js", "view.js", "settings.js", "talk.js", "controls.js", "realtime.js", "voice.js",
           "capture-worklet.js")
STATIC = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
          **{f"/{name}": (name, "text/javascript") for name in SCRIPTS}}
RECORD = 1 + 2 * PACKET                      # one flag byte, the caller's packet, the agent's packet
# Bit 1 marks playback, 2 a caller taking the floor, 4 a veto on a playback stop.
MAX_RECORDS = 64
MAX_BODY = 256 * 1024
LOGS = ROOT / "runs" / "mic-console"     # one file per test call; git ignores runs/
LOCAL = ("127.0.0.1", "localhost")
POLICY = {  # name: (lowest, highest, whole number)
    "end_of_turn_threshold": (0, 1, False), "silence_slope": (0, 100, False), "hold_threshold": (0, 1, False),
    "max_hold_ms": (0, 10_000, True), "barge_in_threshold": (0, 1, False), "echo_threshold": (0, 1, False),
    "reply_timeout_ms": (0, 10_000, True)}


def number(value, name: str, low: float, high: float, whole: bool = False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number")
    if whole and int(value) != value:
        raise ValueError(f"{name} must be a whole number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return int(value) if whole else float(value)


def flag(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def reads(value, name: str, allowed=None) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 8:
        raise ValueError(f"{name} must list 1 to 8 times in milliseconds")
    times = tuple(number(v, name, 50, 5000, whole=True) for v in value)
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"{name} must increase")
    if allowed is not None and times not in allowed:
        raise ValueError(f"{name} must be 500, 800 or both")
    return times


def parse(payload, models: dict[str, ModelFile]) -> dict:
    """Check everything the page sends. A policy value left out comes from the model file."""
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    model = models.get(payload.get("model")) if isinstance(payload.get("model"), str) else None
    if model is None:
        raise ValueError("unknown model: pick one from the list")
    policy, host = payload.get("policy", {}), payload.get("host", {})
    if not isinstance(policy, dict) or not isinstance(host, dict):
        raise ValueError("policy and host must be objects")
    if set(policy) - set(POLICY):
        raise ValueError(f"unknown policy settings: {', '.join(sorted(set(policy) - set(POLICY)))}")
    languages = payload.get("languages")
    if languages is not None and (not isinstance(languages, list) or len(languages) > 64
                                  or any(not isinstance(code, str) or len(code) > 16 for code in languages)):
        raise ValueError("languages must be a short list of codes")
    profile = payload.get("turn_profile", "general")
    if profile not in ("general", "indic"):
        raise ValueError("turn_profile must be general or indic")
    detector = host.get("detector", "adaptive")
    if detector not in DETECTORS:
        raise ValueError(f"detector must be one of {', '.join(DETECTORS)}")
    return dict(
        model=model, threads=number(payload.get("threads", 4), "threads", 1, 8, whole=True),
        one_read=flag(payload.get("one_read", False), "one_read"),
        languages=tuple(languages) if languages else None, turn_profile=profile,
        policy={key: number(policy[key], key, *POLICY[key]) for key in POLICY if policy.get(key) is not None},
        pause_reads=reads(host.get("pause_reads", PAUSE_READS), "pause_reads"),
        overlap_reads=reads(host.get("overlap_reads", OVERLAP_READS), "overlap_reads",
                            allowed=((500,), (800,), (500, 800))),
        detector=detector, raw_echo=flag(host.get("raw_echo_when_silent", False), "raw_echo_when_silent"))


def synthesize(text) -> bytes:
    """A WAV of the text in the computer's own voice (macOS `say`), 16 kHz mono. Nothing leaves the computer."""
    program = shutil.which("say")
    if program is None:
        raise LookupError("this computer has no built-in voice; choose an audio file instead")
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    text = "".join(ch for ch in text if ch.isprintable() or ch == "\n").strip()
    if not 0 < len(text) <= 800:
        raise ValueError("the text must have 1 to 800 characters")
    with tempfile.TemporaryDirectory(prefix="cuewise-voice-") as folder:
        source, target = Path(folder, "text.txt"), Path(folder, "voice.wav")
        source.write_text(text, encoding="utf-8")
        subprocess.run([program, "-o", str(target), "--data-format=LEI16@16000", "-f", str(source)], check=True,
                       timeout=30, capture_output=True)
        return target.read_bytes()


class Console:
    """The loaded model and the one test call in progress."""

    def __init__(self, root: Path = ROOT, cache: Path | None = None, agent: Agent | None = None, logs: Path | None = None):
        self.root, self.cache, self.agent = root, cache, agent or Agent()
        self.journal = Journal(logs)       # no folder: nothing is written
        self.lock = threading.Lock()
        self.key = self.engine = self.load_ms = None
        self.sessions: dict[str, ConsoleSession] = {}
        self.voices: dict[str, bytes] = {}

    def models(self) -> list[ModelFile]:
        return discover(self.root, self.cache)

    def open(self, payload, *, preview=False) -> dict:
        from cuewise import Cuewise, Policy
        from cuewise.models import sha256

        with self.lock:
            config = parse(payload, {m.id: m for m in self.models()})
            model = config["model"]
            digest = sha256(model.path)
            if model.digest and digest != model.digest:
                raise ValueError("The preview file differs from its measured build. Choose another model.")
            key = (model.id, digest, config["threads"], config["one_read"],
                   config["languages"], config["turn_profile"], tuple(sorted(config["policy"].items())))
            if key != self.key:
                started = time.perf_counter()
                engine = Cuewise.load(model.path, policy=Policy(**config["policy"]), threads=config["threads"],
                                      one_read=config["one_read"], languages=config["languages"],
                                      turn_profile=config["turn_profile"])
                self.key, self.engine = key, engine
                self.load_ms = round((time.perf_counter() - started) * 1000)
            engine = self.engine
            detector, running = make_detector(engine, config["detector"], config["overlap_reads"])
            filtering = "noise_gain" in engine._outputs
            if filtering:
                from cuewise.suppression import NoiseSuppression
                suppressor = NoiseSuppression(engine)
                running += " · room filter (+8 ms)"
            sid = None
            if config["one_read"]:
                config["pause_reads"] = config["pause_reads"][:1]
            if not preview:
                record = flag(payload.get("agent", False), "agent")
                sid = uuid.uuid4().hex
                self.sessions = {sid: ConsoleSession(engine, detector, config["pause_reads"], config["raw_echo"],
                                                     retain_turns=record, suppressor=suppressor if filtering else None)}
                # Late provider replies can only update their own instance.
                self.agent = Agent(self.agent.keys, self.agent.send)
            info = dict(
                sid=sid, supports_veto=True, load_ms=self.load_ms, detector=running, voice=shutil.which("say") is not None,
                model=dict(id=model.id, label=model.label, sha256=digest[:12],
                           megabytes=round(model.path.stat().st_size / 1e6, 1), heads=list(engine.heads),
                           skills=list(engine.skills)+(["noise_suppression"] if filtering else []), languages=list(engine.languages),
                           turn_profiles=list(engine.turn_profiles), hears_agent=engine.hears_agent),
                config=dict(threads=config["threads"], one_read=config["one_read"],
                            languages=list(engine.language_list or ()), turn_profile=engine.turn_profile,
                            policy={**asdict(engine.policy), "reply_timeout_ms": engine.policy.timeout_ms},
                            host=dict(pause_reads=list(config["pause_reads"]),
                                      overlap_reads=list(config["overlap_reads"]), detector=config["detector"],
                                      raw_echo_when_silent=config["raw_echo"])))
            path = None if preview else self.journal.begin(sid, dict(model=info["model"], config=info["config"],
                                                        load_ms=info["load_ms"], detector=running, agent=record))
        info["log"] = str(path.relative_to(self.root)) if path and path.is_relative_to(self.root) else (str(path) if path else None)
        return info

    def close(self, sid: str) -> dict:
        with self.lock:
            session = self.sessions.pop(sid, None)
            if session is not None:
                session.reset()
                self.agent = Agent(self.agent.keys, self.agent.send)
            return dict(closed=session is not None)

    def for_call(self, sid: str) -> Agent:
        with self.lock:
            if sid and sid not in self.sessions:
                raise LookupError("this call has ended")
            if self.sessions and (not sid or not self.sessions[sid].retain_turns):
                raise ValueError("start an Agent call first")
            return self.agent

    def audio(self, sid: str, body: bytes) -> dict:
        if not body or len(body) % RECORD or len(body) > MAX_RECORDS * RECORD:
            raise ValueError(f"send 1 to {MAX_RECORDS} records of {RECORD} bytes")
        if any(v not in (0, 1, 2, 3, 5) for v in body[::RECORD]):
            raise ValueError("invalid playback flag")
        with self.lock:
            session = self.sessions.get(sid)
            if session is None:
                raise LookupError("this test call has ended; press Start again")
            started = time.perf_counter()
            frames, events, processed = [], [], bytearray()
            for offset in range(0, len(body), RECORD):
                record = body[offset:offset + RECORD]
                mic, ref = record[1:1 + PACKET], record[1 + PACKET:]
                transcription = None
                if session.suppressor is not None and session.retain_turns:
                    # Keep the original VAD/echo clock. Both forms of STT
                    # receive the same filtered samples, including pre-roll.
                    transcription, _ = session.suppressor.push(mic, ref)
                    processed.extend(transcription)
                f, e = session.push(mic, ref, bool(record[0] & 1), bool(record[0] & 2),
                                    transcription=transcription, veto=bool(record[0] & 4))
                frames += f
                events += e
            result = dict(frames=frames, events=events, process_ms=round((time.perf_counter() - started) * 1000, 2))
            if processed:
                result["filtered"] = base64.b64encode(processed).decode("ascii")
            return result

    def hear(self, sid: str, payload) -> dict:
        """Agent mode: the caller turn(s) the page names, as text. The network call runs outside the lock."""
        first, last = (payload.get(name) if isinstance(payload, dict) else None for name in ("first", "last"))
        if not all(isinstance(turn, int) and not isinstance(turn, bool) for turn in (first, last)):
            raise ValueError("first and last must be turn numbers")
        with self.lock:
            session = self.sessions.get(sid)
            if session is None:
                raise LookupError("this test call has ended; press Start again")
            if "committed" in payload:
                if first != last:
                    raise ValueError("stream review needs one turn")
                pcm, lead = session.streamed_audio(last, payload.get("samples"))
            else:
                pcm, lead = session.turn_audio(first, last), 0
            agent = self.agent
        return agent.hear(pcm, payload, lead)

    def voice(self, payload) -> bytes:
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if text not in self.voices:
            wav = synthesize(text)
            if len(self.voices) >= 8:
                self.voices.pop(next(iter(self.voices)))
            self.voices[text] = wav
        return self.voices[text]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    console: Console

    def log_message(self, *args):  # thirty packets a second would flood the terminal
        pass

    def _send(self, status: int, body: bytes, kind: str):
        self.send_response(status)
        self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith("text/") else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload):
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _voice(self, agent, payload):
        """The agent's reply as audio, passed on piece by piece so the page can start playing at the first one.
        Nothing is sent before the first 20 ms of audio, so a refusal still arrives as an ordinary error."""
        held, begun = bytearray(), False

        def forward(piece: bytes):
            nonlocal begun
            held.extend(piece)
            if len(held) < 640:
                return
            if not begun:
                begun = True
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            self.wfile.write(b"%x\r\n" % len(held) + bytes(held) + b"\r\n")
            self.wfile.flush()
            held.clear()

        try:
            audio = agent.speak(payload, forward)
        except Exception:
            if not begun:
                raise
            self.close_connection = True      # the audio broke off part-way: the page sees the stream fail
            return
        if not begun:
            return self._send(200, audio, "application/octet-stream")
        tail = b"%x\r\n" % len(held) + bytes(held) + b"\r\n" if held else b""
        self.wfile.write(tail + b"0\r\n\r\n")

    def _compose(self, agent, payload):
        """Return ordinary JSON for one sentence or two newline-delimited records."""
        begun = False

        def write(row):
            nonlocal begun
            data = json.dumps(row).encode() + b"\n"
            if not begun:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                begun = True
            self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
            self.wfile.flush()

        try:
            result = agent.think(payload, on_lead=write)
            if not begun:
                return self._json(200, result)
            write(result)
            self.wfile.write(b"0\r\n\r\n")
        except Exception:
            if not begun:
                raise
            self.close_connection = True

    def _local(self) -> bool:
        """Only this computer's own pages may use the server."""
        port = self.server.server_address[1]
        allowed = {f"{name}:{port}" for name in LOCAL}
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") in allowed and self.headers.get("Sec-Fetch-Site") != "cross-site"
                and (origin is None or origin in {f"http://{host}" for host in allowed}))

    def do_GET(self):
        path = urlsplit(self.path).path
        if not self._local():
            return self._json(403, dict(error="open this page as http://localhost on this computer"))
        if path in STATIC:
            name, kind = STATIC[path]
            if not (HERE / "static" / name).is_file():
                return self._json(404, dict(error="missing console asset"))
            return self._send(200, (HERE / "static" / name).read_bytes(), kind)
        if path == "/api/models":
            return self._json(200, [dict(id=m.id, label=m.label) for m in self.console.models()])
        if path == "/api/status":
            with self.console.lock:
                active = bool(self.console.sessions)
            return self._json(200, dict(active=active, supports_veto=True))
        if path == "/api/agent":
            return self._json(200, self.console.agent.status())
        self._json(404, dict(error="not found"))

    def do_POST(self):
        url = urlsplit(self.path)
        sid = parse_qs(url.query).get("sid", [""])[0]
        self.request_sid = sid
        try:
            if not self._local():
                self.close_connection = True
                return self._json(403, dict(error="open this page as http://localhost on this computer"))
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                self.close_connection = True
                return self._json(413, dict(error="request too large or empty"))
            body = self.rfile.read(length)
            if url.path == "/api/audio":
                return self._json(200, self.console.audio(sid, body))
            payload = json.loads(body)
            if url.path == "/api/preview":
                return self._json(200, self.console.open(payload, preview=True))
            if url.path == "/api/close":
                return self._json(200, self.console.close(sid))
            if url.path == "/api/session":
                return self._json(200, self.console.open(payload))
            if url.path == "/api/voice":
                return self._send(200, self.console.voice(payload), "audio/wav")
            agent = self.console.agent
            if url.path == "/api/agent/hear":
                return self._json(200, self.console.hear(sid, payload))
            if url.path in ("/api/agent/speak", "/api/agent/think", "/api/agent/undo", "/api/agent/reset",
                            "/api/agent/realtime", "/api/agent/warm"):
                agent = self.console.for_call(sid)
            if url.path == "/api/agent/realtime":
                if not sid:
                    raise ValueError("start an Agent call first")
                return self._json(200, agent.realtime(payload))
            if url.path == "/api/agent/think" and isinstance(payload, dict) and payload.get("stream") is True:
                return self._compose(agent, payload)
            if url.path == "/api/agent/speak":
                return self._voice(agent, payload)
            if url.path == "/api/log":
                written = self.console.journal.write(entries(payload), parse_qs(url.query).get("sid", [""])[0])
                return self._json(200, dict(written=written))
            if url.path == "/api/agent/keys":
                return self._json(200, dict(keys=agent.keys.update(payload), vertex_project=agent.keys.project()))
            steps = {"/api/agent/think": agent.think, "/api/agent/undo": agent.undo, "/api/agent/warm": agent.warm,
                     "/api/agent/options": lambda _: agent.options(), "/api/agent/reset": lambda _: agent.reset()}
            if url.path in steps:
                return self._json(200, steps[url.path](payload))
            self._json(404, dict(error="not found"))
        except (BrokenPipeError, ConnectionResetError):
            # The caller resumed or stopped. The browser aborted its request.
            self.close_connection = True
        except LookupError as error:
            self._fail(url.path, 404, dict(error=str(error.args[0]) if error.args else "not found"))
        except (ValueError, subprocess.SubprocessError) as error:
            self._fail(url.path, 400, dict(error=str(error)))
        except ProviderError as error:  # the text is already free of keys
            self._fail(url.path, 502, dict(error=str(error), provider=error.provider))
        except Exception as error:
            traceback.print_tb(error.__traceback__)
            self._fail(url.path, 500, dict(error="Unexpected error in the local console"))

    def _fail(self, path: str, status: int, payload: dict):
        """Answers with an error and keeps it in the current call's record (except a failure of the record itself)."""
        if path != "/api/log":
            self.console.journal.write([dict(type="server_error", path=path, status=status, **payload)],
                                       self.request_sid or None)
        self._json(status, payload)


def serve(port: int = 8787, console: Console | None = None) -> ThreadingHTTPServer:
    handler = type("ConsoleHandler", (Handler,), dict(console=console or Console(logs=LOGS)))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8787)
    server = serve(parser.parse_args().port)
    print(f"Cuewise mic console: http://localhost:{server.server_address[1]}  (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
