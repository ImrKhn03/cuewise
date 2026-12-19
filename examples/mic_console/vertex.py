"""Gemini on Vertex AI, signed in with a Google Cloud service-account key file.

The key file is read once and only its parts are kept, in this process's memory. Signing in is Google's
server-to-server flow: a short statement signed with the account's private key (RS256) is exchanged for an access
token that lasts an hour, and only that token goes to Vertex AI. The private key itself is never sent anywhere.
Shapes follow Google's references as read on 18 Dec 2026.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

import providers
from providers import Client, ProviderError, listed, scrub

TOKEN_URL = "https://oauth2.googleapis.com/token"
SCOPE = "https://www.googleapis.com/auth/cloud-platform"
GRANT = "urn:ietf:params:oauth:grant-type:jwt-bearer"
LOCATION = re.compile(r"[a-z][a-z0-9-]{1,30}")
PROJECT = re.compile(r"[a-z0-9][a-z0-9.:\-]{2,62}")
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]{3,250}")
KEY_ID = re.compile(r"[A-Za-z0-9]{8,64}")
PEM = re.compile(r"-----BEGIN (RSA )?PRIVATE KEY-----(.+?)-----END (?:RSA )?PRIVATE KEY-----", re.S)
MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash")   # names used in Google's own examples
LARGEST = 32 * 1024                                                # bytes: a key file is about 2 KB
RSA = bytes.fromhex("2a864886f70d010101")                           # the object id that marks an RSA key
SHA256 = bytes.fromhex("3031300d060960864801650304020105000420")    # what precedes a SHA-256 digest in a signature
NOT_A_KEY = "The private key in the Vertex AI key file cannot be read."


def _item(data: bytes, at: int) -> tuple[int, bytes, int]:
    """One DER item: its tag, its content, and where the next item starts."""
    if at + 2 > len(data):
        raise ValueError(NOT_A_KEY)
    tag, size, at = data[at], data[at + 1], at + 2
    if size & 0x80:
        count = size & 0x7F
        if not 1 <= count <= 4 or at + count > len(data):
            raise ValueError(NOT_A_KEY)
        size, at = int.from_bytes(data[at:at + count], "big"), at + count
    if at + size > len(data):
        raise ValueError(NOT_A_KEY)
    return tag, data[at:at + size], at + size


def _items(data: bytes) -> list[tuple[int, bytes]]:
    found, at = [], 0
    while at < len(data):
        tag, content, at = _item(data, at)
        found.append((tag, content))
    return found


def _inside(items: list[tuple[int, bytes]], index: int, tag: int) -> bytes:
    if len(items) <= index or items[index][0] != tag:
        raise ValueError(NOT_A_KEY)
    return items[index][1]


def private_key(pem: str) -> tuple[int, int, int]:
    """The modulus and the public and private exponents of an RSA key in PEM form: PKCS#8, as Google writes it, or
    PKCS#1. No message here ever quotes the key."""
    found = PEM.search(pem) if isinstance(pem, str) else None
    if not found:
        raise ValueError(NOT_A_KEY)
    try:
        body = base64.b64decode("".join(found[2].split()), validate=True)
    except ValueError:
        raise ValueError(NOT_A_KEY) from None
    fields = _items(_inside(_items(body), 0, 0x30))
    if not found[1]:                                   # PKCS#8 wraps the key: a version, the kind of key, the key
        kind = _items(_inside(fields, 1, 0x30))
        if _inside(kind, 0, 0x06) != RSA:
            raise ValueError("The private key in the Vertex AI key file is not an RSA key.")
        fields = _items(_inside(_items(_inside(fields, 2, 0x04)), 0, 0x30))
    numbers = [int.from_bytes(_inside(fields, index, 0x02), "big") for index in range(4)]
    _, modulus, public, private = numbers
    if modulus.bit_length() < 2048 or public < 3 or public % 2 == 0 or not 1 < private < modulus:
        raise ValueError(NOT_A_KEY)
    return modulus, public, private


def sign(key: tuple[int, int, int], message: bytes) -> bytes:
    """An RS256 signature of the message: RSASSA-PKCS1-v1_5 over SHA-256."""
    modulus, public, private = key
    size = (modulus.bit_length() + 7) // 8
    digest = SHA256 + hashlib.sha256(message).digest()
    padded = int.from_bytes(b"\x00\x01" + b"\xff" * (size - len(digest) - 3) + b"\x00" + digest, "big")
    signature = pow(padded, private, modulus)
    if pow(signature, public, modulus) != padded:      # a damaged key must not produce a signature
        raise ValueError(NOT_A_KEY)
    return signature.to_bytes(size, "big")


@dataclass(frozen=True)
class ServiceAccount:
    """What signing in needs from a key file. The key is left out of every printed form."""
    email: str
    project: str
    key_id: str | None
    key: tuple[int, int, int] = field(repr=False, compare=False)

    @classmethod
    def parse(cls, text) -> ServiceAccount:
        """Read the text of a key file. Every refusal says what is wrong without quoting the file."""
        if not isinstance(text, str) or not 0 < len(text) <= LARGEST:
            raise ValueError("That is not a Google service-account key file.")
        try:
            data = json.loads(text)
        except ValueError:
            raise ValueError("The Vertex AI key file is not valid JSON. Choose the .json file Google gave you.") from None
        if not isinstance(data, dict):
            raise ValueError("That is not a Google service-account key file.")
        if data.get("type") != "service_account":
            raise ValueError('Vertex AI needs a service-account key file: one whose "type" is "service_account".')
        if data.get("token_uri", TOKEN_URL) != TOKEN_URL or data.get("universe_domain", "googleapis.com") != "googleapis.com":
            raise ValueError("This key file signs in somewhere other than Google's public cloud, which is not supported.")
        email, project, key_id = data.get("client_email"), data.get("project_id"), data.get("private_key_id")
        if not isinstance(email, str) or not EMAIL.fullmatch(email):
            raise ValueError("The Vertex AI key file has no valid client_email.")
        if not isinstance(project, str) or not PROJECT.fullmatch(project):
            raise ValueError("The Vertex AI key file has no valid project_id.")
        key_id = key_id if isinstance(key_id, str) and KEY_ID.fullmatch(key_id) else None
        return cls(email, project, key_id, private_key(data.get("private_key")))


class Session:
    """One service account and its current access token."""

    def __init__(self, account: ServiceAccount):
        self.account, self.lock, self.token, self.until = account, threading.Lock(), "", 0.0

    def __repr__(self) -> str:
        return f"Session(project={self.account.project!r})"


def load(path: str) -> Session:
    """The key file that a GOOGLE_APPLICATION_CREDENTIALS variable points at."""
    file = Path(path).expanduser()
    if not file.is_file() or file.stat().st_size > LARGEST:
        raise ValueError("it does not point at a key file")
    return Session(ServiceAccount.parse(file.read_text(encoding="utf-8")))


def _b64(data: bytes) -> bytes:
    return base64.urlsafe_b64encode(data).rstrip(b"=")


def _compact(value: dict) -> bytes:
    return _b64(json.dumps(value, separators=(",", ":")).encode())


class Vertex(Client):
    """Gemini through Vertex AI's generateContent. Nothing is stored there: the conversation is sent on every turn."""
    provider = "vertex"
    levels: dict[str, str | None] = {}     # per model: the thinking level it accepted
    unstreamed: set[str] = set()           # models whose stream carried no text

    @staticmethod
    def said(event: dict) -> str:
        first = event.get("candidates")
        first = first[0] if isinstance(first, list) and first and isinstance(first[0], dict) else {}
        content = first.get("content") if isinstance(first.get("content"), dict) else {}
        return "".join(part["text"] for part in listed(content.get("parts"), "text") if not part.get("thought"))

    def __init__(self, session: Session, send=providers.send, location: str = "global", clock=time.time):
        if not isinstance(location, str) or not LOCATION.fullmatch(location):
            raise ValueError("The Vertex AI location is not a valid name")
        self.session, self.send, self.location, self.clock = session, send, location, clock

    @property
    def key(self) -> str:                  # what error texts must never show
        return self.session.token

    @property
    def base(self) -> str:
        return "https://aiplatform.googleapis.com" if self.location == "global" \
            else f"https://{self.location}-aiplatform.googleapis.com"

    def token(self) -> str:
        """The access token. A new one is asked for five minutes before the current one runs out."""
        held, account = self.session, self.session.account
        with held.lock:
            now = self.clock()
            if held.token and now < held.until - 300:
                return held.token
            header = {"alg": "RS256", "typ": "JWT"} | ({"kid": account.key_id} if account.key_id else {})
            claims = {"iss": account.email, "scope": SCOPE, "aud": TOKEN_URL, "iat": int(now) - 10, "exp": int(now) + 3590}
            unsigned = _compact(header) + b"." + _compact(claims)
            assertion = (unsigned + b"." + _b64(sign(account.key, unsigned))).decode()
            body = urllib.parse.urlencode({"grant_type": GRANT, "assertion": assertion}).encode()
            try:
                status, answer = self.send("POST", TOKEN_URL, {"Content-Type": "application/x-www-form-urlencoded"},
                                           body, 30.0)
            except (OSError, ValueError) as error:
                text = scrub(str(error), assertion)[:200]
                raise self.fail(0, f"Google sign-in could not be reached: {text}") from None
            try:
                data = json.loads(answer)
            except ValueError:
                data = None
            data = data if isinstance(data, dict) else {}
            token, life = data.get("access_token"), data.get("expires_in")
            if not 200 <= status < 300 or not isinstance(token, str) or not token:
                why = ": ".join(data[name] for name in ("error", "error_description") if isinstance(data.get(name), str))
                why = scrub(why, assertion)[:300] or "no details"
                raise self.fail(status, f"Google refused the Vertex AI key file (HTTP {status}): {why}")
            held.token = token
            held.until = now + (life if type(life) in (int, float) and life > 0 else 3600)
            return token

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token()}"}

    def call(self, method: str, path: str, **options) -> bytes:
        try:
            return super().call(method, path, **options)
        except ProviderError as error:
            if error.status == 401:        # the token was refused: sign in again on the next request
                with self.session.lock:
                    self.session.token = ""
            raise

    def reply(self, model: str, system: str, turns: list[dict]) -> tuple[str, dict]:
        contents = []
        for turn in turns:
            contents.append({"role": "user", "parts": [{"text": turn["user"]}]})
            if turn.get("agent") is None:
                continue
            # Gemini asks for its own turns back as it sent them, signatures included.
            own = turn.get("raw") if turn.get("by") == self.provider else None
            same = isinstance(own, dict) and own.get("model") == model and isinstance(own.get("parts"), list)
            contents.append({"role": "model", "parts": own["parts"] if same and own["parts"] else [{"text": turn["agent"]}]})
        project = urllib.parse.quote(self.session.account.project, safe="")
        path = (f"/v1/projects/{project}/locations/{self.location}/publishers/google/models/"
                f"{urllib.parse.quote(model, safe='')}:generateContent")

        def payload(level):
            body = {"contents": contents, "systemInstruction": {"parts": [{"text": system}]}}
            if level:
                body["generationConfig"] = {"thinkingConfig": {"thinkingLevel": level.upper()}}
            return body

        live = path.replace(":generateContent", ":streamGenerateContent?alt=sse")
        text = self.streamed(model, lambda post: self.least_thinking(live, payload, model, self.levels, post), self.said)
        if text:
            return text, None       # its parts are not kept from a stream: the next turn sends the words alone
        data = self.least_thinking(path, payload, model, self.levels)
        first = data.get("candidates") if isinstance(data, dict) else None
        first = first[0] if isinstance(first, list) and first and isinstance(first[0], dict) else {}
        content = first.get("content") if isinstance(first.get("content"), dict) else {}
        parts = content.get("parts") if isinstance(content.get("parts"), list) else []
        text = " ".join(part["text"] for part in listed(parts, "text") if not part.get("thought"))
        if not text.strip():
            feedback = data.get("promptFeedback") if isinstance(data, dict) else None
            why = first.get("finishReason") or (feedback.get("blockReason") if isinstance(feedback, dict) else None)
            raise self.fail(200, f"Vertex AI returned no text (reason: {scrub(str(why or 'unknown'), self.key)[:60]})")
        return " ".join(text.split()), dict(model=model, parts=parts)

    def models(self) -> list[str]:
        """Signing in is the check that the key file works. The names are suggestions: any Gemini model the project
        can use may be typed in."""
        self.token()
        return list(MODELS)
