"""The accounts behind agent mode, asked from the console itself only for what they offer: ElevenLabs' voices and
voice models, Gemini's and OpenAI's text models. Gemini through Vertex AI, with a service-account key file, is in
vertex.py. The call's speech, transcripts and replies run in the Pipecat engine (pipecat_engine.py).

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


def send(method: str, url: str, headers: dict, body: bytes | None = None, timeout: float = 30.0):
    """One HTTPS request. Returns (status, body) for every answer the service gives."""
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
            data = response.read()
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


class Client:
    provider = base = ""

    def __init__(self, key: str, send=send):
        self.key, self.send = key, send

    def headers(self) -> dict:
        raise NotImplementedError

    def fail(self, status: int, text: str) -> ProviderError:
        return ProviderError(self.provider, status, text)

    def call(self, method: str, path: str, *, body: bytes | None = None, kind: str = "application/json",
             timeout: float = 30.0) -> bytes:
        headers = dict(self.headers())
        if body is not None:
            headers["Content-Type"] = kind
        try:
            status, answer = self.send(method, self.base + path, headers, body, timeout)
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


def listed(items, key: str) -> list[dict]:
    return [item for item in (items if isinstance(items, list) else []) if isinstance(item, dict)
            and isinstance(item.get(key), str)]


class ElevenLabs(Client):
    provider, base = "elevenlabs", ELEVENLABS

    def headers(self) -> dict:
        return {"xi-api-key": self.key}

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

    def headers(self) -> dict:
        return {"x-goog-api-key": self.key, "Api-Revision": "2026-05-20"}

    def models(self) -> list[str]:
        data = self.json("GET", "/v1beta/models?pageSize=200")
        found = listed(data.get("models") if isinstance(data, dict) else None, "name")
        return text_models((model["name"].split("/")[-1] for model in found), "gemini-")


class OpenAI(Client):
    """The Responses API, without server-side storage."""
    provider, base = "openai", OPENAI

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"}

    def models(self) -> list[str]:
        data = self.json("GET", "/v1/models")
        found = listed(data.get("data") if isinstance(data, dict) else None, "id")
        return text_models((model["id"] for model in found), "gpt-")
