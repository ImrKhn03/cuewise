"""Agent mode of the mic console: the keys, the voice and model lists, and the checked settings of a Pipecat call.

Keys live in this process's memory only. They are never written to disk, logged or sent back to the page.
"""
from __future__ import annotations

import os
import re
import sys
import threading

import providers
import vertex
from providers import NAMES, ElevenLabs, Gemini, OpenAI
from vertex import Vertex

ENV = {"elevenlabs": ("ELEVENLABS_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
       "openai": ("OPENAI_API_KEY",)}
VERTEX_FILE = "GOOGLE_APPLICATION_CREDENTIALS"      # Google's usual variable: the path of a service-account key file
PROVIDERS = (*ENV, "vertex")
WRITERS = {"gemini": Gemini, "openai": OpenAI, "vertex": Vertex}
KEY = re.compile(r"[\x21-\x7e]{8,400}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,79}")
VOICE = re.compile(r"[A-Za-z0-9]{6,64}")
LANGUAGE = re.compile(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})?")
PROMPT = ("You are a friendly voice assistant talking with a caller in real time. Answer in one or two short "
          "sentences of plain spoken language, with no lists, markdown, emojis or stage directions. Reply in the "
          "language the caller uses. If what you heard is unclear or cut off, ask the caller to say it again.")
DEFAULTS = dict(provider="gemini", models=dict(gemini="gemini-4-hydrogen", openai="gpt-6-luna",
                                               vertex="gemini-4-hydrogen"), location="global",
                tts_model="eleven_flash_v2_5", voice="JBFqnCBsd6RMkjVDRZzb", language="",
                prompt=PROMPT, greet=True, greeting="Hi! How can I help you today?")


class MissingKey(ValueError):
    def __init__(self, provider: str):
        what = "key file" if provider == "vertex" else "API key"
        super().__init__(f"Add your {NAMES[provider]} {what} in Settings, under Agent.")


class Keys:
    """The API keys of this run, and the Vertex AI sign-in made from a key file. Environment variables fill them at
    the start; the page can set or remove them."""

    def __init__(self, environ=None):
        environ = os.environ if environ is None else environ
        self._lock, self._keys = threading.Lock(), {}
        for provider, variables in ENV.items():
            for variable in variables:
                value = (environ.get(variable) or "").strip()
                if KEY.fullmatch(value):
                    self._keys[provider] = value
                    break
        path = (environ.get(VERTEX_FILE) or "").strip()
        if path:
            try:
                self._keys["vertex"] = vertex.load(path)
            except (OSError, ValueError) as error:
                print(f"{VERTEX_FILE} was not used: {error}", file=sys.stderr)

    def __repr__(self) -> str:
        return f"Keys({self.status()})"

    def status(self) -> dict[str, bool]:
        with self._lock:
            return {provider: provider in self._keys for provider in PROVIDERS}

    def project(self) -> str | None:
        """The Google Cloud project of the Vertex AI key file: a name, not a secret."""
        with self._lock:
            held = self._keys.get("vertex")
        return held.account.project if held else None

    def get(self, provider: str):
        with self._lock:
            if provider not in self._keys:
                raise MissingKey(provider)
            return self._keys[provider]

    def update(self, payload) -> dict[str, bool]:
        """A string sets a key and null removes it. A provider that is left out keeps what it has. For vertex the
        string is the text of a service-account key file; only what signing in needs is kept from it."""
        if not isinstance(payload, dict) or not payload or set(payload) - set(PROVIDERS):
            raise ValueError("send keys for elevenlabs, gemini, openai or vertex")
        checked = {}
        for provider, value in payload.items():
            if value is None:
                checked[provider] = None
            elif provider == "vertex":
                checked[provider] = vertex.Session(vertex.ServiceAccount.parse(value))
            elif isinstance(value, str) and KEY.fullmatch(value.strip()):
                checked[provider] = value.strip()
            else:
                raise ValueError(f"That does not look like a {NAMES[provider]} API key.")
        with self._lock:
            for provider, value in checked.items():
                if value is None:
                    self._keys.pop(provider, None)
                else:
                    self._keys[provider] = value
        return self.status()


def words(value, name: str, limit: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    value = "".join(ch for ch in value if ch.isprintable() or ch in "\n\t").strip()
    if not 0 < len(value) <= limit:
        raise ValueError(f"{name} must have 1 to {limit} characters")
    return value


def named(value, name: str, pattern=NAME) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{name} is not a valid name")
    return value


class Agent:
    def __init__(self, keys: Keys | None = None, send=providers.send):
        self.keys, self.send = keys or Keys(), send

    def status(self) -> dict:
        return dict(keys=self.keys.status(), defaults=DEFAULTS, vertex_project=self.keys.project())

    def engine_settings(self, payload) -> dict:
        """The Pipecat engine's settings for a call: the page's agent settings, checked, and the keys they need.
        For Vertex AI the key file stays here: the engine gets an access token signed in for this call."""
        payload = payload if isinstance(payload, dict) else {}
        provider = payload.get("provider", DEFAULTS["provider"])
        if not isinstance(provider, str) or provider not in WRITERS:
            raise ValueError("the language model must be gemini, openai or vertex")
        keys = {"elevenlabs": self.keys.get("elevenlabs")}
        if provider == "vertex":
            location = named(payload.get("location") or DEFAULTS["location"], "The Vertex AI location", vertex.LOCATION)
            keys["vertex"] = dict(token=self._writer(provider, payload).token(), project=self.keys.project(),
                                  location=location)
        else:
            keys[provider] = self.keys.get(provider)
        language, greeting = payload.get("language") or "", payload.get("greeting") or ""
        switches = {name: payload.get(name, default) for name, default in (("interruptions", True), ("pace", False))}
        if not all(isinstance(value, bool) for value in switches.values()):
            raise ValueError("interruptions and pace must be true or false")
        agent = dict(provider=provider,
                     model=named(payload.get("model", DEFAULTS["models"][provider]), "The language model"),
                     prompt=words(payload.get("prompt", PROMPT), "The agent's instructions", 4000),
                     voice=named(payload.get("voice", DEFAULTS["voice"]), "The voice", VOICE),
                     tts_model=named(payload.get("tts_model", DEFAULTS["tts_model"]), "The voice model"),
                     language=named(language, "The speech language", LANGUAGE) if language else "",
                     greeting=words(greeting, "The greeting", 500) if greeting else "", **switches)
        return dict(keys=keys, agent=agent)

    def _ears(self) -> ElevenLabs:
        return ElevenLabs(self.keys.get("elevenlabs"), self.send)

    def _writer(self, provider: str, payload=None):
        """The client that writes replies. Vertex AI also needs to know where the project runs its models."""
        if provider != "vertex":
            return WRITERS[provider](self.keys.get(provider), self.send)
        location = (payload or {}).get("location") or DEFAULTS["location"]
        location = named(location, "The Vertex AI location", vertex.LOCATION)
        return Vertex(self.keys.get(provider), self.send, location)

    def options(self) -> dict:
        """Voices and model names from the accounts whose keys are set. A list that fails is named, not fatal."""
        have, problems = self.keys.status(), {}

        def ask(provider: str, what: str, call):
            try:
                return call() if have[provider] else []
            except (providers.ProviderError, MissingKey) as error:
                problems[what] = str(error)
                return []

        return dict(voices=ask("elevenlabs", "voices", lambda: self._ears().voices()),
                    tts_models=ask("elevenlabs", "tts_models", lambda: self._ears().models()),
                    models={provider: ask(provider, provider, lambda p=provider: self._writer(p).models())
                            for provider in WRITERS},
                    problems=problems)


