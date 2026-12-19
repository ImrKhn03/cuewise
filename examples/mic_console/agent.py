"""Agent mode of the mic console: the keys, the conversation, and the three steps of a spoken reply.

The page can commit a live transcript and start speaking while the next sentence is generated.
Keys live in this process's memory only. They are never written to disk, logged or sent back to the page.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time

import privacy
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
                stt_model="scribe_v3", tts_model="eleven_flash_v2_5", voice="JBFqnCBsd6RMkjVDRZzb", language="",
                prompt=PROMPT, greet=True, greeting="Hi! How can I help you today?")
MEMORY = 30            # exchanges the language model is shown
TOKENS = {"stt": "realtime_scribe", "tts": "tts_websocket"}
SHORTEST = 2 * 3200    # bytes: under 0.2 s there is nothing to transcribe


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


def whole(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 10 ** 9:
        raise ValueError(f"{name} must be a turn number")
    return value


def since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


class Agent:
    def __init__(self, keys: Keys | None = None, send=providers.send):
        self.keys, self.send = keys or Keys(), send
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> dict:
        """A new call: the agent forgets the conversation."""
        with self.lock:
            self.turns, self.cancelled, self.opening = [], set(), None
        return dict(ok=True)

    def status(self) -> dict:
        return dict(keys=self.keys.status(), defaults=DEFAULTS, vertex_project=self.keys.project())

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

    def hear(self, pcm: bytes, payload, lead: int = 0) -> dict:
        """The caller's turn as text. With `mask`, also what a recording may keep of it; with `pace`, how fast the
        agent's voice should speak to match the caller. The first `lead` samples come before the turn: they are
        masked with the rest, then left out of the recording."""
        payload = payload if isinstance(payload, dict) else {}
        model = named(payload.get("stt_model", DEFAULTS["stt_model"]), "The speech-to-text model")
        language = payload.get("language") or None
        if language is not None:
            language = named(language, "The speech language", LANGUAGE)
        mask = privacy.options(payload)
        ears, seconds = self._ears(), round(max(0, len(pcm) - 2 * lead) / 32000, 2)
        if len(pcm) < SHORTEST:
            return dict(text="", ms=0, seconds=seconds)
        started = time.perf_counter()
        if "committed" in payload:
            data = payload["committed"]
            if not isinstance(data, dict) or not isinstance(data.get("text"), str) or not data["text"].strip():
                raise ValueError("missing transcript")
            if not data.get("words"):      # the service's final text without its word times
                data = dict(data, words=[dict(text=word) for word in data["text"].split()])
            heard = ears.transcript(data)
            tokens = heard["words"]
            if not tokens or any(w["at"] is None for w in tokens):
                raise ValueError("unmatched word times")
            if mask:
                entities = data.get("entities") or []
                if (mask["detect"] and not isinstance(data.get("entities"), list)
                        or len(heard["entities"]) != len(entities)
                        or any(not 0 <= item["start"] < item["end"] <= len(data["text"])
                               for item in heard["entities"])):
                    raise ValueError("unmatched entity offsets")
                # Times that do not fit this turn's audio are dropped: the text is still masked, the recording withheld.
                if any(privacy._timed(w) and not 0 <= w["start"] <= w["end"] <= len(pcm) / 32000 for w in tokens):
                    for word in tokens:
                        word["start"] = word["end"] = None
        else:
            heard = ears.transcribe(pcm, model, language, mask["detect"] if mask else None)
        out = dict(text=heard["text"], language=heard["language"], ms=since(started), seconds=seconds)
        if mask:
            out["kept"] = privacy.review(pcm, heard, mask, lead)
        if payload.get("pace") is True:
            out["pace"] = privacy.pace(heard)
        return out

    def realtime(self, payload=None) -> dict:
        """A single-use token for one live connection from the page: "stt" hears the caller, "tts" speaks."""
        kind = (payload or {}).get("kind", "stt") if isinstance(payload, dict) else "stt"
        if kind not in TOKENS:
            raise ValueError('kind must be "stt" or "tts"')
        ears = self._ears()
        data = ears.json("POST", f"/v1/single-use-token/{TOKENS[kind]}", timeout=5)
        token = data.get("token") if isinstance(data, dict) else None
        if not isinstance(token, str) or not token or token == ears.key:
            raise ears.fail(200, "Could not start a live connection")
        return dict(token=token)

    def warm(self, payload=None) -> dict:
        """Open the connections a reply will need before the caller finishes, and sign in to Vertex AI ahead."""
        payload = payload if isinstance(payload, dict) else {}
        provider = payload.get("provider", DEFAULTS["provider"])
        if not isinstance(provider, str) or provider not in WRITERS:
            raise ValueError("the language model must be gemini, openai or vertex")
        status = self.keys.status()
        opened = [providers.warm(providers.ELEVENLABS)] if status.get("elevenlabs") else []
        if status.get(provider):
            writer = self._writer(provider, payload)
            opened.append(providers.warm(writer.base))
            if provider == "vertex":
                writer.token()
        return dict(opened=sum(opened))

    def think(self, payload, on_lead=None) -> dict:
        """The reply text. The exchange is remembered unless the page has already cancelled this turn."""
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        turn = whole(payload.get("turn"), "turn")
        provider = payload.get("provider", DEFAULTS["provider"])
        if not isinstance(provider, str) or provider not in WRITERS:
            raise ValueError("the language model must be gemini, openai or vertex")
        model = named(payload.get("model", DEFAULTS["models"][provider]), "The language model")
        said = words(payload.get("text"), "What the caller said", 4000)
        system = words(payload.get("prompt", PROMPT), "The agent's instructions", 4000)
        if payload.get("interrupted"):
            part = words(payload["interrupted"], "The interrupted reply", 2000)
            said = f'[The caller interrupted your last reply. They heard only: "{part}"]\n{said}'
        writer = self._writer(provider, payload)
        with self.lock:
            if self.opening:
                system += f'\nYou opened the call by saying: "{self.opening}"'
            turns = self.turns[-MEMORY:] + [dict(user=said, agent=None)]
        started = time.perf_counter()
        if on_lead and payload.get("deltas") is True:
            # The page's voice connection takes the text as it is written, as Pipecat and our engine do.
            send, on_lead = on_lead, None
            writer.on_text = lambda part: part and send(dict(delta=part))
        # Only forward a complete sentence once a second one has begun.
        # Never synthesize reasoning, partial words or an unconfirmed user turn.
        prefix = ""
        def token(part):
            nonlocal prefix
            prefix += part
            text = " ".join(prefix.split())
            match = re.match(r"^(.{15,}?[.!?。！？।])\s+\S", text)
            if match and len(match[1]) <= 1000:
                writer.on_text = None
                on_lead(dict(text=match[1], ms=since(started), first_ms=writer.first_ms))

        if on_lead:
            writer.on_text = token
        text, raw = writer.reply(model, system, turns)
        with self.lock:
            if turn in self.cancelled:
                self.cancelled.discard(turn)
            else:
                self.turns.append(dict(id=turn, user=said, agent=text, raw=raw, by=provider))
                del self.turns[:-MEMORY]
        return dict(text=text, ms=since(started), first_ms=writer.first_ms)

    def undo(self, payload) -> dict:
        """The page dropped a reply before it was spoken: forget that exchange, now or when it arrives."""
        turn = whole(payload.get("turn") if isinstance(payload, dict) else None, "turn")
        with self.lock:
            kept = [exchange for exchange in self.turns if exchange.get("id") != turn]
            if len(kept) == len(self.turns):
                self.cancelled.add(turn)
            self.turns = kept
        return dict(ok=True)

    def speak(self, payload, on_chunk=None) -> bytes:
        """The reply as mono PCM16 at 16 kHz. With `on_chunk`, each piece is handed over as it arrives."""
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        text = words(payload.get("text"), "The text to speak", 2000)
        voice = named(payload.get("voice", DEFAULTS["voice"]), "The voice", VOICE)
        model = named(payload.get("tts_model", DEFAULTS["tts_model"]), "The voice model")
        speed = payload.get("speed")
        if speed is not None and not (type(speed) in (int, float) and 0.7 <= speed <= 1.2):
            raise ValueError("The voice speed must be a number from 0.7 to 1.2")
        audio = self._ears().speak(text, voice, model, speed, on_chunk)
        if payload.get("opening") is True:
            with self.lock:
                self.opening = text
        return audio
