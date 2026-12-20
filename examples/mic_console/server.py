"""Local microphone test console for Cuewise models. It serves one page on this computer only.

    .venv-train/bin/python examples/mic_console/server.py       # then open http://localhost:8787

In Observe mode the page sends 32 ms packets of microphone audio to this process, which runs the real runtime and
answers with its events. In Agent mode the page sends them to a Pipecat engine this process starts for the call
(pipecat_engine.py): Cuewise takes the turns there, ElevenLabs hears and speaks, Gemini or OpenAI writes the replies,
with the keys the user gave (see agent.py). Audio is processed in memory and never written to disk.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "python")]

from agent import ENV, VERTEX_FILE, Agent  # noqa: E402
from cuewise.host import DETECTORS, OVERLAP_READS, PACKET, PAUSE_READS, Host, make_detector  # noqa: E402
from journal import Journal, entries  # noqa: E402
from models_found import ModelFile, discover, version_of  # noqa: E402,F401
from providers import ProviderError  # noqa: E402

SCRIPTS = ("app.js", "core.js", "view.js", "settings.js", "talk.js", "controls.js", "capture-worklet.js", "pipecat.js")
STATIC = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
          **{f"/{name}": (name, "text/javascript") for name in SCRIPTS}}
RECORD = 1 + 2 * PACKET                      # one flag byte (1 while the agent plays), the caller's packet, the agent's
MAX_RECORDS = 64
MAX_BODY = 256 * 1024
LOGS = ROOT / "runs" / "mic-console"     # one file per test call; git ignores runs/
LOCAL = ("127.0.0.1", "localhost")
PIPECAT = [str(ROOT / ".venv-pipecat" / "bin" / "python"), str(HERE / "pipecat_engine.py")]
PIPECAT_START_S = 60
KEY_VARIABLES = {name for names in ENV.values() for name in names} | {VERTEX_FILE}
POLICY = {  # name: (lowest, highest, whole number); the continuation hold stays off
    "end_of_turn_threshold": (0, 1, False), "silence_slope": (0, 100, False), "barge_in_threshold": (0, 1, False),
    "echo_threshold": (0, 1, False), "reply_timeout_ms": (0, 10_000, True)}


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
        languages=tuple(languages) if languages else None, turn_profile=profile,
        policy={key: number(policy[key], key, *POLICY[key]) for key in POLICY if policy.get(key) is not None},
        pause_reads=reads(host.get("pause_reads", PAUSE_READS), "pause_reads"),
        overlap_reads=reads(host.get("overlap_reads", OVERLAP_READS), "overlap_reads",
                            allowed=((500,), (800,), (500, 800))),
        detector=detector)


def engine_config(config: dict) -> dict:
    """The model settings an Agent call's Pipecat engine runs with: the ones the page chose, checked above."""
    return dict(policy=dict(config["policy"]), pause_reads=list(config["pause_reads"]),
                overlap_reads=list(config["overlap_reads"]), detector=config["detector"],
                languages=list(config["languages"]) if config["languages"] else None,
                turn_profile=config["turn_profile"], threads=config["threads"])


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


@dataclass
class Call:
    """One test call. In Observe mode the console reads the model itself; an Agent call's reads run in its Pipecat
    engine, with these model settings."""
    host: Host | None = None
    engine: dict | None = None


class Console:
    """The loaded model and the one test call in progress."""

    def __init__(self, root: Path = ROOT, cache: Path | None = None, agent: Agent | None = None, logs: Path | None = None,
                 pipecat: list[str] = PIPECAT):
        self.root, self.cache, self.agent = root, cache, agent or Agent()
        self.journal = Journal(logs)       # no folder: nothing is written
        self.lock = threading.Lock()
        self.key = self.engine = self.load_ms = None
        self.pipecat_command, self.pipecat, self.call_model = pipecat, None, None
        self.sessions: dict[str, Call] = {}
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
            key = (model.id, digest, config["threads"],
                   config["languages"], config["turn_profile"], tuple(sorted(config["policy"].items())))
            if key != self.key:
                started = time.perf_counter()
                engine = Cuewise.load(model.path, policy=Policy(**config["policy"]), threads=config["threads"],
                                      languages=config["languages"],
                                      turn_profile=config["turn_profile"])
                self.key, self.engine = key, engine
                self.load_ms = round((time.perf_counter() - started) * 1000)
            engine = self.engine
            detector, running = make_detector(engine, config["detector"], config["overlap_reads"])
            filtering = "noise_gain" in engine._outputs
            sid = None
            if not preview:
                record = flag(payload.get("agent", False), "agent")
                sid = uuid.uuid4().hex
                self.end_pipecat()
                self.call_model = model.path
                if record:
                    running += " · room filter before speech-to-text" if filtering else ""
                    self.sessions = {sid: Call(engine=engine_config(config))}
                else:
                    self.sessions = {sid: Call(host=Host(engine, detector, config["pause_reads"]))}
            info = dict(
                sid=sid, load_ms=self.load_ms, detector=running, voice=shutil.which("say") is not None,
                model=dict(id=model.id, label=model.label, sha256=digest[:12],
                           megabytes=round(model.path.stat().st_size / 1e6, 1), heads=list(engine.heads),
                           skills=list(engine.skills)+(["noise_suppression"] if filtering else []), languages=list(engine.languages),
                           turn_profiles=list(engine.turn_profiles), hears_agent=engine.hears_agent),
                config=dict(threads=config["threads"],
                            languages=list(engine.language_list or ()), turn_profile=engine.turn_profile,
                            policy={**asdict(engine.policy), "reply_timeout_ms": engine.policy.timeout_ms},
                            host=dict(pause_reads=list(config["pause_reads"]),
                                      overlap_reads=list(config["overlap_reads"]), detector=config["detector"])))
            path = None if preview else self.journal.begin(sid, dict(model=info["model"], config=info["config"],
                                                        load_ms=info["load_ms"], detector=running, agent=record))
        info["log"] = str(path.relative_to(self.root)) if path and path.is_relative_to(self.root) else (str(path) if path else None)
        return info

    def close(self, sid: str) -> dict:
        with self.lock:
            call = self.sessions.pop(sid, None)
            if call is not None:
                self.end_pipecat()
            return dict(closed=call is not None)

    def start_pipecat(self, sid: str, payload, origins: list[str]) -> dict:
        """Starts the Pipecat engine for this Agent call and answers where the page connects. The keys go to the
        engine on its stdin; a call that is replaced or closed meanwhile takes the engine down with it."""
        with self.lock:
            call = self.sessions.get(sid)
            if call is None or call.engine is None:
                raise LookupError("this test call has ended; press Start again")
            agent, model = self.agent, self.call_model
        settings = dict(agent.engine_settings(payload), model=str(model), cuewise=call.engine)
        if not Path(self.pipecat_command[0]).exists():
            raise LookupError("Pipecat is not installed: .venv-pipecat is missing (see examples/mic_console/README.md)")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        command = [*self.pipecat_command, "--port", str(port), *(f"--origin={origin}" for origin in origins)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                   env={name: value for name, value in os.environ.items() if name not in KEY_VARIABLES})
        try:
            process.stdin.write(json.dumps(settings) + "\n")
            process.stdin.close()
            answer = self._first_line(process)
        except BaseException:
            process.kill()
            raise
        if not answer.get("ready"):
            process.kill()
            raise ValueError(f"Pipecat did not start: {answer.get('error') or 'see the server log'}")
        with self.lock:
            if self.sessions.get(sid) is not call:
                process.kill()
                raise LookupError("this test call has ended; press Start again")
            self.end_pipecat()
            self.pipecat = process
        return dict(url=f"ws://127.0.0.1:{port}")

    @staticmethod
    def _first_line(process) -> dict:
        ready, _, _ = select.select([process.stdout], [], [], PIPECAT_START_S)
        line = process.stdout.readline() if ready else ""
        try:
            answer = json.loads(line) if line else {}
        except ValueError:
            answer = {}
        return answer if isinstance(answer, dict) else {}

    def end_pipecat(self):
        process, self.pipecat = self.pipecat, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()

    def audio(self, sid: str, body: bytes) -> dict:
        if not body or len(body) % RECORD or len(body) > MAX_RECORDS * RECORD:
            raise ValueError(f"send 1 to {MAX_RECORDS} records of {RECORD} bytes")
        if any(v not in (0, 1) for v in body[::RECORD]):
            raise ValueError("invalid playback flag")
        with self.lock:
            call = self.sessions.get(sid)
            if call is None:
                raise LookupError("this test call has ended; press Start again")
            if call.host is None:
                raise ValueError("an Agent call's audio goes to its Pipecat engine")
            started = time.perf_counter()
            frames, events = [], []
            for offset in range(0, len(body), RECORD):
                record = body[offset:offset + RECORD]
                f, e = call.host.push(record[1:1 + PACKET], record[1 + PACKET:], bool(record[0]))
                frames += f
                events += e
            return dict(frames=frames, events=events, process_ms=round((time.perf_counter() - started) * 1000, 2))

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
            return self._json(200, dict(active=active))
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
            if url.path == "/api/agent/pipecat":
                port = self.server.server_address[1]
                return self._json(200, self.console.start_pipecat(sid, payload, [f"http://{host}:{port}" for host in LOCAL]))
            if url.path == "/api/log":
                written = self.console.journal.write(entries(payload), parse_qs(url.query).get("sid", [""])[0])
                return self._json(200, dict(written=written))
            if url.path == "/api/agent/keys":
                return self._json(200, dict(keys=agent.keys.update(payload), vertex_project=agent.keys.project()))
            if url.path == "/api/agent/options":
                return self._json(200, agent.options())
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
    finally:
        server.RequestHandlerClass.console.end_pipecat()


if __name__ == "__main__":
    main()
