"""The outside services of agent mode: ElevenLabs hears and speaks, Gemini or OpenAI writes the reply.
Gemini through Vertex AI, with a service-account key file, is in vertex.py.

Request and answer shapes follow the providers' public API references as read on 17 Dec 2026. Each client takes
its key and a `send` function, so tests can stand in for the network. A key only ever goes into a request header
for its own provider: redirects are refused, and error texts are scrubbed before anyone sees them.
"""
from __future__ import annotations

import http.client
import json
import re
import ssl
import threading
import time
import uuid
from urllib.parse import urlsplit

ELEVENLABS = "https://api.elevenlabs.io"
GEMINI = "https://generativelanguage.googleapis.com"
OPENAI = "https://api.openai.com"
NAMES = {"elevenlabs": "ElevenLabs", "gemini": "Gemini", "openai": "OpenAI", "vertex": "Vertex AI"}
# API keys, Google access tokens and signed statements, wherever they turn up in a text.
SECRET = re.compile(r"\b(?:sk-|sk_|AIza|ya29\.)[\w*.\-]{6,}|\beyJ[\w\-]{8,}\.[\w\-]{8,}\.[\w\-]{8,}")
# Words in a model name that mean it is not a plain text model.
NOT_TEXT = ("tts", "audio", "image", "embed", "live", "realtime", "transcribe", "translate", "search", "video",
            "moderation", "computer", "robotics", "codex")


class ProviderError(Exception):
    """A provider refused or could not be reached. The text is safe to show: it never holds a key."""

    def __init__(self, provider: str, status: int, text: str):
        super().__init__(text)
        self.provider, self.status = provider, status


# Open HTTPS connections, kept per host between requests as voice engines do: a new TLS handshake costs 150-300 ms.
# http.client never follows a redirect, so a key cannot be carried to another address.
_IDLE: dict[str, list[http.client.HTTPSConnection]] = {}
_IDLE_LOCK = threading.Lock()
_TLS = ssl.create_default_context()
_STALE = (http.client.RemoteDisconnected, http.client.CannotSendRequest, http.client.BadStatusLine,
          ConnectionResetError, BrokenPipeError, ConnectionAbortedError)


def _connection(host: str, timeout: float, fresh=False) -> tuple[http.client.HTTPSConnection, bool]:
    with _IDLE_LOCK:
        idle = _IDLE.get(host)
        connection = None
        while idle and not fresh:
            candidate = idle.pop()
            if candidate.sock is not None and time.monotonic() - candidate.kept_at < 10:
                connection = candidate
                break
            candidate.close()
    if connection is None:
        return http.client.HTTPSConnection(host, timeout=timeout, context=_TLS), False
    connection.timeout = timeout
    if connection.sock is not None:
        connection.sock.settimeout(timeout)
    return connection, True


def _keep(host: str, connection: http.client.HTTPSConnection):
    with _IDLE_LOCK:
        idle = _IDLE.setdefault(host, [])
        if len(idle) < 4:
            connection.kept_at = time.monotonic()
            return idle.append(connection)
    connection.close()


def warm(url: str, timeout: float = 5.0) -> bool:
    """Open a connection to the host of `url` ahead of the first request. Sends nothing."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        return False
    connection = http.client.HTTPSConnection(parts.netloc, timeout=timeout, context=_TLS)
    try:
        connection.connect()
    except OSError:
        connection.close()
        return False
    _keep(parts.netloc, connection)
    return True


def send(method: str, url: str, headers: dict, body: bytes | None = None, timeout: float = 30.0, on_chunk=None):
    """One HTTPS request. Returns (status, body) for every answer the service gives. With `on_chunk`, each piece
    of a successful answer is also handed over the moment it arrives."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("only https addresses are allowed")
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    for attempt in (0, 1):
        # A retry after a remote close must use a fresh connection, even
        # when the pool contains several sockets from the same old call.
        connection, reused = _connection(parts.netloc, timeout, fresh=bool(attempt))
        try:
            connection.request(method, target, body=body, headers=headers)
            response = connection.getresponse()
        except _STALE:
            connection.close()
            if reused and attempt == 0:      # the service had closed an idle connection: nothing was answered
                continue
            raise
        except BaseException:
            connection.close()
            raise
        try:
            if on_chunk is None or not 200 <= response.status < 300:
                data = response.read()
            else:
                pieces = []
                while piece := response.read1(16384):
                    pieces.append(piece)
                    on_chunk(piece)
                data = b"".join(pieces)
        except BaseException:
            connection.close()
            raise
        if response.will_close:
            connection.close()
        else:
            _keep(parts.netloc, connection)
        return response.status, data
    raise ConnectionError("no connection")


def scrub(text: str, key: str) -> str:
    """The text without the key, or anything that looks like one."""
    if key:
        text = text.replace(key, "[key]")
    return " ".join(SECRET.sub("[key]", text).split())


def reason(body: bytes, key: str) -> str:
    """The provider's own explanation, taken from the usual places in an error answer."""
    text = body[:2000].decode("utf-8", "replace")
    try:
        data = json.loads(body)
        found = data.get("error", data.get("detail", data)) if isinstance(data, dict) else data
        if isinstance(found, list) and found:
            found = found[0]
        if isinstance(found, dict):
            found = found.get("message") or found.get("msg") or found.get("status") or found
        text = found if isinstance(found, str) else json.dumps(found)
    except ValueError:
        pass
    return scrub(text, key)[:300] or "no details"


def multipart(fields: dict[str, str], name: str, filename: str, data: bytes) -> tuple[bytes, str]:
    """A multipart/form-data body with text fields and one file. Returns (body, content type)."""
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
             for key, value in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                 "Content-Type: application/octet-stream\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def events(body: bytes) -> list[dict]:
    """The JSON objects of a server-sent event stream. A piece that is not complete yet is left out."""
    found = []
    for block in body.replace(b"\r\n", b"\n").split(b"\n\n"):
        data = b"\n".join(line[5:].strip() for line in block.split(b"\n") if line.startswith(b"data:"))
        try:
            event = json.loads(data) if data else None
        except ValueError:
            continue
        if isinstance(event, dict):
            found.append(event)
    return found


class Client:
    provider = base = ""
    on_text = None
    streaming = True          # replies are asked for as a stream, which is what gives a time to first token
    first_ms = None           # that time for the last reply, when its stream carried text

    def __init__(self, key: str, send=send):
        self.key, self.send = key, send

    def headers(self) -> dict:
        raise NotImplementedError

    def fail(self, status: int, text: str) -> ProviderError:
        return ProviderError(self.provider, status, text)

    def call(self, method: str, path: str, *, body: bytes | None = None, kind: str = "application/json",
             timeout: float = 30.0, on_chunk=None) -> bytes:
        headers = dict(self.headers())
        if body is not None:
            headers["Content-Type"] = kind
        try:
            more = {} if on_chunk is None else {"on_chunk": on_chunk}
            status, answer = self.send(method, self.base + path, headers, body, timeout, **more)
        except (OSError, ValueError, http.client.HTTPException) as error:  # no network, a timeout, a cut answer
            text = scrub(str(error), self.key)[:200]
            raise self.fail(0, f"{NAMES[self.provider]} could not be reached: {text}") from None
        if not 200 <= status < 300:
            raise self.fail(status, f"{NAMES[self.provider]} answered HTTP {status}: {reason(answer, self.key)}")
        return answer

    def json(self, method: str, path: str, payload=None, **options):
        body = None if payload is None else json.dumps(payload).encode()
        try:
            return json.loads(self.call(method, path, body=body, **options))
        except ValueError:
            raise self.fail(200, f"{NAMES[self.provider]} sent an answer that is not JSON") from None

    def stream(self, path: str, payload: dict, said) -> list[dict]:
        """Post the payload and read the answer as a stream of events. `said(event)` is the reply text an event
        carries; `first_ms` becomes the time until the first event that carries any."""
        started, held = time.perf_counter(), bytearray()
        received = 0

        def piece(data: bytes):
            nonlocal received
            held.extend(data)
            if self.first_ms is not None and not self.on_text:
                return
            current = events(bytes(held))
            for event in current[received:]:
                part = said(event)
                if part:
                    if self.first_ms is None:
                        self.first_ms = round((time.perf_counter() - started) * 1000)
                    if self.on_text:
                        self.on_text(part)
            received = len(current)

        self.first_ms = None
        return events(self.call("POST", path, body=json.dumps(payload).encode(), timeout=45.0, on_chunk=piece))

    def streamed(self, model: str, ask, said) -> str:
        """The reply text of a streamed request: `ask(post)` makes it with `post(path, body)`. Empty when the
        stream carried no text; that model is then asked the plain way from now on."""
        if not self.streaming or model in self.unstreamed:
            return ""
        try:
            text = "".join(said(event) for event in ask(lambda path, body: self.stream(path, body, said)))
        except ProviderError as error:
            if error.status not in (400, 404, 405, 501):     # the plain request will say what is wrong
                raise
            text = ""
        if not text.strip():
            self.unstreamed.add(model)
            self.first_ms = None
        return " ".join(text.split())

    def plainly(self, path: str, body: dict):
        self.first_ms = None
        return self.json("POST", path, body, timeout=45.0)

    def retry_without(self, path: str, payload: dict, option: str, word: str, known: set, post=None):
        """Post the payload. A model that refuses the optional setting is asked again without it, and remembered."""
        post, payload = post or self.plainly, dict(payload)
        if payload.get("model") in known:
            payload.pop(option, None)
        try:
            return post(path, payload)
        except ProviderError as error:
            if error.status != 400 or option not in payload or word not in str(error).lower():
                raise
            known.add(payload["model"])
            del payload[option]
            return post(path, payload)

    def least_thinking(self, path: str, build, model: str, known: dict, post=None):
        """Post build(level) with the lowest thinking level the model accepts, and with no setting at all if it
        accepts none: a spoken reply should not wait for long reasoning. What a model accepted is remembered, so
        only its first request can take more than one try."""
        post = post or self.plainly
        ladder = ["low", None] if model.startswith("gemini-4") else ["minimal", "low", None]   # Gemini 4 refuses "minimal"
        if known.get(model, "") in ladder:
            ladder = ladder[ladder.index(known[model]):]
        for level in ladder:
            try:
                data = post(path, build(level))
            except ProviderError as error:
                if level is None or error.status != 400 or "thinking" not in str(error).lower():
                    raise
                continue
            known[model] = level
            return data
        raise self.fail(0, "no request was made")   # not reached: the last step has no level and returns or raises


def listed(items, key: str) -> list[dict]:
    return [item for item in (items if isinstance(items, list) else []) if isinstance(item, dict)
            and isinstance(item.get(key), str)]


class ElevenLabs(Client):
    provider, base = "elevenlabs", ELEVENLABS

    def headers(self) -> dict:
        return {"xi-api-key": self.key}

    def transcribe(self, pcm: bytes, model: str, language: str | None = None, detect: str | None = None) -> dict:
        """Speech to text for mono PCM16 at 16 kHz: the text, each word with its times and its place in the text,
        and, when `detect` names a category such as pii, the entities that were found."""
        fields = {"model_id": model, "file_format": "pcm_s16le_16", "tag_audio_events": "false"}
        if language:
            fields["language_code"] = language
        if detect:
            fields["entity_detection"] = detect
        body, kind = multipart(fields, "file", "turn.pcm", pcm)
        try:
            data = json.loads(self.call("POST", "/v1/speech-to-text", body=body, kind=kind,
                                        timeout=min(15., 5.+len(pcm)/64000)))
        except ValueError:
            raise self.fail(200, "ElevenLabs sent a transcript that is not JSON") from None
        return self.transcript(data)

    def transcript(self, data) -> dict:
        text = data.get("text") if isinstance(data, dict) else None
        if not isinstance(text, str):
            raise self.fail(200, "ElevenLabs sent a transcript without text")
        words, cursor = [], 0
        for item in listed(data.get("words"), "text"):       # words, the spaces between them, and sounds
            at = text.find(item["text"], cursor) if item["text"] else -1
            cursor = at + len(item["text"]) if at >= 0 else cursor
            if item.get("type", "word") == "word" and item["text"].strip():
                words.append(dict(text=item["text"].strip(), start=item.get("start"), end=item.get("end"),
                                  at=[at, cursor] if at >= 0 else None))
        entities = [dict(type=entity["entity_type"][:60].lower(), start=entity["start_char"], end=entity["end_char"])
                    for entity in listed(data.get("entities"), "entity_type")
                    if type(entity.get("start_char")) is int and type(entity.get("end_char")) is int]
        return dict(text=" ".join(text.split()), language=data.get("language_code"), words=words, entities=entities)

    def speak(self, text: str, voice: str, model: str, speed: float | None = None, on_chunk=None) -> bytes:
        """Text to speech as mono PCM16 at 16 kHz, the rate the page plays and the model hears. With `on_chunk`
        the audio is asked for as a stream and each piece is handed over as it arrives."""
        payload = {"text": text, "model_id": model}
        if speed is not None:
            payload["voice_settings"] = {"speed": speed}
        body = json.dumps(payload).encode()
        path = f"/v1/text-to-speech/{voice}{'/stream' if on_chunk else ''}?output_format=pcm_16000"
        audio = self.call("POST", path, body=body, on_chunk=on_chunk)
        if len(audio) < 320:
            raise self.fail(200, "ElevenLabs sent no audio")
        return audio[:len(audio) - len(audio) % 2]

    def voices(self) -> list[dict]:
        data = self.json("GET", "/v2/voices?page_size=100")
        found = listed(data.get("voices") if isinstance(data, dict) else None, "voice_id")
        return [dict(id=voice["voice_id"], name=str(voice.get("name") or voice["voice_id"])[:80]) for voice in found]

    def models(self) -> list[dict]:
        data = self.json("GET", "/v1/models")
        found = listed(data.get("models") if isinstance(data, dict) else data, "model_id")
        return [dict(id=model["model_id"], name=str(model.get("name") or model["model_id"])[:80])
                for model in found if model.get("can_do_text_to_speech")]


def text_models(names, prefix: str) -> list[str]:
    return sorted({name for name in names if name.startswith(prefix) and not any(word in name for word in NOT_TEXT)})


class Gemini(Client):
    """The Interactions API, without server-side storage: the conversation is sent again on every turn."""
    provider, base = "gemini", GEMINI
    levels: dict[str, str | None] = {}   # per model: the thinking level it accepted
    unstreamed: set[str] = set()         # models whose stream carried no text

    @staticmethod
    def said(event: dict) -> str:
        delta = event.get("delta")
        fits = event.get("event_type") == "step.delta" and isinstance(delta, dict) and delta.get("type") == "text"
        return delta["text"] if fits and isinstance(delta.get("text"), str) else ""

    def headers(self) -> dict:
        return {"x-goog-api-key": self.key, "Api-Revision": "2026-05-20"}

    def reply(self, model: str, system: str, turns: list[dict]) -> tuple[str, list]:
        steps = []
        for turn in turns:
            steps.append({"type": "user_input", "content": [{"type": "text", "text": turn["user"]}]})
            if turn.get("agent") is None:
                continue
            # Gemini asks for its own steps back exactly as it sent them.
            own = turn.get("raw") if turn.get("by") == self.provider else None
            steps += own or [{"type": "model_output", "content": [{"type": "text", "text": turn["agent"]}]}]
        def payload(level):
            body = {"model": model, "input": steps, "system_instruction": system, "store": False}
            if level:
                body["generation_config"] = {"thinking_level": level}
            return body

        path = "/v1beta/interactions"
        text = self.streamed(model, lambda post: self.least_thinking(
            path, lambda level: payload(level) | {"stream": True}, model, self.levels, post), self.said)
        if text:
            return text, None       # its steps are not kept from a stream: the next turn sends the words alone
        data = self.least_thinking(path, payload, model, self.levels)
        made = listed(data.get("steps") if isinstance(data, dict) else None, "type")
        text = " ".join(part["text"] for step in made if step["type"] == "model_output"
                        for part in listed(step.get("content"), "text") if part.get("type") == "text")
        if not text.strip():
            status = data.get("status", "unknown") if isinstance(data, dict) else "unknown"
            raise self.fail(200, f"Gemini returned no text (status: {scrub(str(status), self.key)[:60]})")
        return " ".join(text.split()), made

    def models(self) -> list[str]:
        data = self.json("GET", "/v1beta/models?pageSize=200")
        found = listed(data.get("models") if isinstance(data, dict) else None, "name")
        return text_models((model["name"].split("/")[-1] for model in found), "gemini-")


class OpenAI(Client):
    """The Responses API, without server-side storage."""
    provider, base = "openai", OPENAI
    plain: set[str] = set()   # models that refused the reasoning setting
    unstreamed: set[str] = set()

    @staticmethod
    def said(event: dict) -> str:
        fits = event.get("type") == "response.output_text.delta" and isinstance(event.get("delta"), str)
        return event["delta"] if fits else ""

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"}

    def reply(self, model: str, system: str, turns: list[dict]) -> tuple[str, None]:
        messages = []
        for turn in turns:
            messages.append({"role": "user", "content": turn["user"]})
            if turn.get("agent") is not None:
                messages.append({"role": "assistant", "content": turn["agent"]})
        payload = {"model": model, "instructions": system, "input": messages, "store": False,
                   "reasoning": {"effort": "low"}}
        text = self.streamed(model, lambda post: self.retry_without(
            "/v1/responses", payload | {"stream": True}, "reasoning", "reasoning", self.plain, post), self.said)
        if text:
            return text, None
        data = self.retry_without("/v1/responses", payload, "reasoning", "reasoning", self.plain)
        items = listed(data.get("output") if isinstance(data, dict) else None, "type")
        text = " ".join(part["text"] for item in items if item["type"] == "message"
                        for part in listed(item.get("content"), "text") if part.get("type") == "output_text")
        if not text.strip():
            status = data.get("status", "unknown") if isinstance(data, dict) else "unknown"
            raise self.fail(200, f"OpenAI returned no text (status: {scrub(str(status), self.key)[:60]})")
        return " ".join(text.split()), None

    def models(self) -> list[str]:
        data = self.json("GET", "/v1/models")
        found = listed(data.get("data") if isinstance(data, dict) else None, "id")
        return text_models((model["id"] for model in found), "gpt-")
