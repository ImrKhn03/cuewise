"""The console's agent: Pipecat runs the call and Cuewise takes the caller's turns, with every skill of the file.

    .venv-pipecat/bin/python examples/mic_console/pipecat_engine.py --port 8790 --origin http://127.0.0.1:8787

The console server starts it for one call and writes one JSON line to its stdin: the keys, the model file, the
model settings of the call and the agent settings. Keys arrive only that way, never in arguments or the environment.
The page connects to ws://127.0.0.1:<port> and sends the same records as to /api/audio: a flag byte (1: the agent's
voice is playing), 32 ms of the caller's microphone and 32 ms of what the page played, as 16 kHz PCM16. The engine
answers each message with {"type": "reads", "frames", "events"}, shaped like /api/audio's answer, sends the agent's
voice as binary PCM16, and other events as JSON. It prints {"ready": true} once it listens and exits when the page
disconnects.

The pipeline: `CuewiseTurnProcessor` (the model's speech detector, pause reads, interruption reads with the played
audio as echo reference, room filter, pace), ElevenLabs realtime speech-to-text, the user aggregator on Pipecat's
external turn strategies, the language model, ElevenLabs speech.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

RATE = 16_000
PACKET = 1024                                   # bytes in 32 ms of PCM16
RECORD = 1 + 2 * PACKET
HOLD_KEYS = {"hold_threshold", "max_hold_ms"}   # the continuation hold is not used
WHOLE_VOICE = re.compile(r"eleven_v[34]")      # models ElevenLabs' speech websocket does not serve
PROVIDERS = ("gemini", "openai", "vertex")
SECRET = re.compile(r"\b(?:sk-|sk_|AIza|ya29\.)[\w*.\-]{6,}")


def parse(line: str) -> dict:
    """The call's settings, checked. Every refusal names the field without quoting a value."""
    try:
        config = json.loads(line)
    except ValueError:
        raise ValueError("the settings line is not JSON") from None
    if not isinstance(config, dict):
        raise ValueError("the settings line is not a JSON object")
    keys, agent = config.get("keys"), config.get("agent")
    if not isinstance(keys, dict) or not isinstance(agent, dict):
        raise ValueError("keys and agent must be objects")
    if not isinstance(config.get("model"), str) or not Path(config["model"]).exists():
        raise ValueError("model must name a model file that exists")
    provider = agent.get("provider")
    if provider not in PROVIDERS:
        raise ValueError("agent.provider must be gemini, openai or vertex")
    if not isinstance(keys.get("elevenlabs"), str) or not keys["elevenlabs"]:
        raise ValueError("keys.elevenlabs is missing")
    held = keys.get(provider)
    if provider == "vertex":
        if not isinstance(held, dict) or not all(isinstance(held.get(name), str) and held[name]
                                                 for name in ("token", "project", "location")):
            raise ValueError("keys.vertex needs token, project and location")
    elif not isinstance(held, str) or not held:
        raise ValueError(f"keys.{provider} is missing")
    for name in ("model", "prompt", "voice", "tts_model"):
        if not isinstance(agent.get(name), str) or not agent[name].strip():
            raise ValueError(f"agent.{name} is missing")
    for name in ("language", "greeting"):
        if not isinstance(agent.get(name, ""), str):
            raise ValueError(f"agent.{name} must be text")
    for name in ("interruptions", "pace"):
        if not isinstance(agent.get(name, False), bool):
            raise ValueError(f"agent.{name} must be true or false")
    config["cuewise"] = model_settings(config.get("cuewise"))
    return config


def model_settings(given) -> dict:
    """The call's model settings, as the console server checked them for /api/session."""
    from cuewise.host import DETECTORS
    from cuewise.policy import Policy

    if not isinstance(given, dict):
        raise ValueError("cuewise must be an object")
    policy = given.get("policy", {})
    if not isinstance(policy, dict) or set(policy) & HOLD_KEYS:
        raise ValueError("cuewise.policy must be an object without hold settings")
    try:
        Policy(**policy)
    except (TypeError, ValueError):
        raise ValueError("cuewise.policy is not a valid policy") from None
    for name in ("pause_reads", "overlap_reads"):
        times = given.get(name)
        if (not isinstance(times, list) or not times or any(type(t) is not int for t in times)
                or times != sorted(set(times))):
            raise ValueError(f"cuewise.{name} must list increasing whole milliseconds")
    if given.get("detector") not in DETECTORS:
        raise ValueError("cuewise.detector is not a known detector")
    languages = given.get("languages")
    if languages is not None and (not isinstance(languages, list) or not all(isinstance(c, str) for c in languages)):
        raise ValueError("cuewise.languages must list language codes")
    if given.get("turn_profile") not in ("general", "indic") or type(given.get("threads")) is not int:
        raise ValueError("cuewise.turn_profile and cuewise.threads are required")
    return given


def secrets(config: dict) -> list[str]:
    keys = config["keys"]
    found = [keys["elevenlabs"]]
    held = keys[config["agent"]["provider"]]
    found.append(held["token"] if isinstance(held, dict) else held)
    return [value for value in found if value]


def scrubber(config: dict):
    held = secrets(config)

    def scrub(text: str) -> str:
        for value in held:
            text = text.replace(value, "[key]")
        return SECRET.sub("[key]", text)
    return scrub


def records(data: bytes) -> dict | None:
    """The page's records as one audio frame's fields, or None for a malformed message."""
    if not isinstance(data, bytes) or not data or len(data) % RECORD or any(f not in (0, 1) for f in data[::RECORD]):
        return None
    rows = [data[i:i + RECORD] for i in range(0, len(data), RECORD)]
    return dict(audio=b"".join(r[1:1 + PACKET] for r in rows), reference=b"".join(r[1 + PACKET:] for r in rows),
                playing=tuple(bool(r[0]) for r in rows))


def serializer():
    from pipecat.frames.frames import OutputAudioRawFrame, OutputTransportMessageFrame, OutputTransportMessageUrgentFrame
    from pipecat.serializers.base_serializer import FrameSerializer

    from cuewise.integrations.pipecat import CuewiseAudioFrame

    class ConsoleSerializer(FrameSerializer):
        """The page's records in, the agent's voice as PCM16 and events as JSON text out."""

        async def serialize(self, frame):
            if isinstance(frame, OutputAudioRawFrame):
                return frame.audio
            if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
                return json.dumps(frame.message)
            return None

        async def deserialize(self, data):
            fields = records(data)
            return None if fields is None else CuewiseAudioFrame(sample_rate=RATE, num_channels=1, **fields)

    return ConsoleSerializer()


def relay(send, names: dict, scrub, user=None):
    """A Pipecat observer that hands the page each stretch of Cuewise reads and the call's own events. The caller's
    words are the transcripts that reach `user`, the user aggregator."""
    from pipecat.frames.frames import (BotStartedSpeakingFrame, BotStoppedSpeakingFrame, ErrorFrame,
                                       InterruptionFrame, LLMFullResponseStartFrame, LLMTextFrame, MetricsFrame,
                                       ProposedUserStoppedSpeakingFrame, TranscriptionFrame, TTSStartedFrame,
                                       UserStoppedSpeakingFrame, VADUserStartedSpeakingFrame,
                                       VADUserStoppedSpeakingFrame)
    from pipecat.metrics.metrics import TTFBMetricsData
    from pipecat.observers.base_observer import BaseObserver
    from pipecat.processors.frame_processor import FrameDirection

    from cuewise.integrations.pipecat import CuewiseEventsFrame

    class Relay(BaseObserver):
        def __init__(self):
            super().__init__()
            self.turn = self.reply = None
            self.waited = None

        async def emit(self, event: dict):
            await send(event)

        def since(self, start, now):
            return None if start is None else round(now - start)

        async def finish_reply(self):
            reply, self.reply = self.reply, None
            if reply and reply["text"].strip():
                await self.emit(dict(type="agent", text=" ".join(reply["text"].split()), streaming=True,
                                     pipelined=True, **{k: v for k, v in reply.items() if k.endswith("_ms")}))

        async def on_push_frame(self, data):
            frame, now = data.frame, data.timestamp / 1e6
            if isinstance(frame, TranscriptionFrame):
                if data.destination is user and self.turn is not None:
                    self.turn["text"].append(frame.text)
                    self.turn["partial"] = self.turn.get("partial", False) or frame.result == {"cuewise": "partial"}
                return
            # Pipecat broadcasts many frames as two copies, one each way: the downstream copy alone is counted.
            if not data.first_push or (data.direction != FrameDirection.DOWNSTREAM and not isinstance(frame, ErrorFrame)):
                return
            if isinstance(frame, CuewiseEventsFrame):
                for event in frame.events:
                    if event["type"] == "reply":
                        self.waited = round(event["waited_ms"])
                await self.emit(dict(type="reads", frames=frame.rows, events=frame.events))
            elif isinstance(frame, InterruptionFrame):
                await self.emit(dict(type="stop_audio"))
            elif isinstance(frame, VADUserStartedSpeakingFrame) and self.turn is None:
                self.turn = dict(started=now, text=[], ended=None, decided=None)
            elif isinstance(frame, VADUserStoppedSpeakingFrame) and self.turn is not None:
                self.turn["ended"] = now - frame.stop_secs * 1000
            elif isinstance(frame, ProposedUserStoppedSpeakingFrame) and self.turn is not None:
                self.turn["decided"] = now
            elif isinstance(frame, MetricsFrame):
                for item in frame.data:
                    if isinstance(item, TTFBMetricsData) and self.reply is not None:
                        field = {names["llm"]: "first_ms", names["tts"]: "speak_ms"}.get(item.processor)
                        if field and field not in self.reply:
                            self.reply[field] = round(item.value * 1000)
            elif isinstance(frame, UserStoppedSpeakingFrame) and self.turn is not None:
                turn, self.turn = self.turn, None
                ended = turn["ended"] if turn["ended"] is not None else now
                hear = max(0, self.since(turn["decided"], now) or 0)
                text = " ".join(" ".join(turn["text"]).split())
                if text:
                    seconds = round(max(0.0, ended - turn["started"]) / 1000, 2)
                    await self.emit(dict(type="you", text=text, seconds=seconds, streaming=True, hear_ms=hear,
                                         partial=turn.get("partial", False)))
                await self.finish_reply()
                self.reply = dict(text="", ended=ended, decided=now, waited_ms=self.waited, stt_wait_ms=hear)
            elif isinstance(frame, LLMFullResponseStartFrame) and self.reply is None:
                self.reply = dict(text="", ended=None, decided=now)
            elif isinstance(frame, LLMTextFrame) and self.reply is not None:
                self.reply["text"] += frame.text
            elif isinstance(frame, TTSStartedFrame) and self.reply is not None and "think_ms" not in self.reply:
                self.reply["think_ms"] = self.since(self.reply["decided"], now)
            elif isinstance(frame, BotStartedSpeakingFrame):
                if self.reply is not None and self.reply.get("ended") is not None and "response_ms" not in self.reply:
                    self.reply["response_ms"] = self.since(self.reply["ended"], now)
            elif isinstance(frame, BotStoppedSpeakingFrame):
                await self.finish_reply()
            elif isinstance(frame, ErrorFrame):
                await self.emit(dict(type="problem", title="Pipecat reported an error", text=scrub(str(frame.error))[:300]))

    return Relay()


def writer(config: dict):
    """The language model service the page chose."""
    agent, keys = config["agent"], config["keys"]
    provider = agent["provider"]
    if provider == "gemini":
        from pipecat.services.google.llm import GoogleLLMService
        return GoogleLLMService(api_key=keys["gemini"], settings=GoogleLLMService.Settings(
            model=agent["model"], system_instruction=agent["prompt"]))
    if provider == "openai":
        from pipecat.services.openai.llm import OpenAILLMService
        return OpenAILLMService(api_key=keys["openai"], settings=OpenAILLMService.Settings(
            model=agent["model"], system_instruction=agent["prompt"]))
    from google.oauth2.credentials import Credentials
    from pipecat.services.google.vertex.llm import GoogleVertexLLMService

    class SignedInVertex(GoogleVertexLLMService):
        """Vertex AI with the access token the console server signed in for: the key file stays there."""

        @staticmethod
        def _get_credentials(credentials, credentials_path):
            return Credentials(token=credentials)

    held = keys["vertex"]
    return SignedInVertex(credentials=held["token"], project_id=held["project"], location=held["location"],
                          settings=SignedInVertex.Settings(model=agent["model"], system_instruction=agent["prompt"]))


def services(config: dict, http):
    """(speech-to-text, language model, text-to-speech) for the call. `http` is the aiohttp session that the
    streamed-request voice uses for eleven_v3 and eleven_v4; the others speak over ElevenLabs' websocket."""
    from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService
    from pipecat.services.elevenlabs.tts import ElevenLabsHttpTTSService, ElevenLabsTTSService

    agent, key = config["agent"], config["keys"]["elevenlabs"]
    stt = ElevenLabsRealtimeSTTService(api_key=key, settings=ElevenLabsRealtimeSTTService.Settings(
        model="scribe_v2_realtime", language=agent.get("language") or None))
    if WHOLE_VOICE.match(agent["tts_model"]):
        tts = ElevenLabsHttpTTSService(api_key=key, aiohttp_session=http, settings=ElevenLabsHttpTTSService.Settings(
            voice=agent["voice"], model=agent["tts_model"]))
    else:
        tts = ElevenLabsTTSService(api_key=key, settings=ElevenLabsTTSService.Settings(
            voice=agent["voice"], model=agent["tts_model"]))
    return stt, writer(config), tts


def turn_taker(config: dict, tts):
    """Cuewise loaded with the call's settings, taking the turns, with pace updates for `tts` when asked."""
    from pipecat.frames.frames import TTSUpdateSettingsFrame

    from cuewise.integrations.pipecat import CuewiseTurnProcessor
    from cuewise.policy import Policy
    from cuewise.runtime import Cuewise

    given, agent = config["cuewise"], config["agent"]
    model = Cuewise.load(config["model"], policy=Policy(**given["policy"]), threads=given["threads"],
                         languages=given["languages"], turn_profile=given["turn_profile"])
    pace = None
    if agent.get("pace") and hasattr(tts, "Settings"):
        def pace(speed):
            return TTSUpdateSettingsFrame(delta=type(tts).Settings(speed=speed), service=tts)
    return CuewiseTurnProcessor(model, pause_reads=tuple(given["pause_reads"]),
                                overlap_reads=tuple(given["overlap_reads"]), detector=given["detector"],
                                interruptions=agent.get("interruptions", True),
                                pace=pace)


def build(config: dict, port: int, origins: list[str], made=None, on_ready=None, http=None):
    """The call's pipeline worker. `made` stands in for `services(config, http)` in tests."""
    from pipecat.frames.frames import OutputTransportMessageUrgentFrame, TTSSpeakFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (LLMContextAggregatorPair,
                                                                       LLMUserAggregatorParams)
    from pipecat.transports.websocket.server import (SingleClientWebsocketServerParams,
                                                     SingleClientWebsocketServerTransport)
    from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

    from cuewise.integrations.pipecat import CuewiseTranscriptFinalizer

    stt, llm, tts = made if made is not None else services(config, http)
    turns = turn_taker(config, tts)
    transport = SingleClientWebsocketServerTransport(
        params=SingleClientWebsocketServerParams(audio_in_enabled=True, audio_out_enabled=True,
                                                 audio_in_sample_rate=RATE, audio_out_sample_rate=RATE,
                                                 serializer=serializer(), allowed_origins=origins),
        host="127.0.0.1", port=port)
    context = LLMContext()
    aggregators = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
        user_turn_strategies=ExternalUserTurnStrategies()))
    pipeline = Pipeline([transport.input(), turns, stt, CuewiseTranscriptFinalizer(), aggregators.user(), llm, tts,
                         transport.output(), aggregators.assistant()])

    async def send(event: dict):
        await transport.output().send_message(OutputTransportMessageUrgentFrame(message=event))

    names = dict(llm=llm.name, tts=tts.name)
    task = PipelineWorker(pipeline, params=PipelineParams(audio_in_sample_rate=RATE, audio_out_sample_rate=RATE,
                                                        enable_metrics=True),
                        observers=[relay(send, names, scrubber(config), aggregators.user())], enable_rtvi=False)
    greeting = (config["agent"].get("greeting") or "").strip()

    @transport.event_handler("on_websocket_ready")
    async def ready(_transport):
        if on_ready:
            on_ready()

    @transport.event_handler("on_client_connected")
    async def connected(_transport, _websocket):
        await send(dict(type="engine", llm=config["agent"]["model"], stt="scribe_v2_realtime",
                        tts=config["agent"]["tts_model"], detector=turns.detector, room_filter=turns.room_filter))
        if greeting:
            context.add_message({"role": "assistant", "content": greeting})
            await task.queue_frames([TTSSpeakFrame(greeting)])

    @transport.event_handler("on_client_disconnected")
    async def disconnected(_transport, _websocket):
        await task.cancel()

    return task


def quiet_logs(scrub):
    from loguru import logger
    logger.remove()
    logger.add(lambda message: sys.stderr.write(scrub(str(message))), level="WARNING",
               format="pipecat engine | {level} | {message}")


async def run(config: dict, port: int, origins: list[str]):
    import aiohttp
    from pipecat.workers.runner import WorkerRunner
    async with aiohttp.ClientSession() as http:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(build(config, port, origins, http=http,
                                       on_ready=lambda: print(json.dumps({"ready": True}), flush=True)))
        await runner.run()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--origin", action="append", default=[], help="a page address allowed to connect")
    args = parser.parse_args(argv)
    try:
        config = parse(sys.stdin.readline())
    except ValueError as error:
        print(json.dumps({"error": str(error)}), flush=True)
        return 2
    scrub = scrubber(config)
    quiet_logs(scrub)
    try:
        asyncio.run(run(config, args.port, args.origin))
    except Exception:
        import traceback
        sys.stderr.write(scrub(traceback.format_exc()))
        return 1
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    sys.exit(main())
