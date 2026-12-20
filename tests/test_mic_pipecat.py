"""The console's Pipecat engine, offline: a spoken caller goes in over the websocket as the page's records, Cuewise's
reads and the agent's voice come back. Speech-to-text, the language model and speech are stand-ins; the Cuewise
file, its turn processor and Pipecat's external turn strategies are the real ones.

    PYTHONPATH=python:examples/mic_console .venv-pipecat/bin/python -m pytest -q tests/test_mic_pipecat.py
"""
from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pipecat")
websockets = pytest.importorskip("websockets")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "examples" / "mic_console")]
import pipecat_engine as engine  # noqa: E402

MODEL = ROOT / "runs" / "full-v098" / "room-filter" / "cuewise-full.onnx"
ORIGIN = "http://127.0.0.1:8787"
REPLY = "Sure, a table for two at eight."


CUEWISE = dict(policy={}, pause_reads=[200, 500, 800, 1200], overlap_reads=[500, 800], detector="adaptive",
               languages=None, turn_profile="general", threads=2)


def config(**agent) -> dict:
    return dict(model=str(MODEL), keys=dict(elevenlabs="sk_test_eleven_000000", gemini="AIza_test_gemini_000000"),
                cuewise=dict(CUEWISE, policy={}),
                agent=dict(provider="gemini", model="test-model", prompt="Be brief.", voice="voice", tts_model="tts",
                           language="", greeting="", interruptions=True, pace=False) | agent)


def record(mic: bytes, playing: bool = False) -> bytes:
    return bytes([int(playing)]) + mic + bytes(len(mic))


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def caller(folder: Path) -> bytes:
    """A sentence in the computer's voice, then two seconds of silence, as 16 kHz PCM16."""
    say = shutil.which("say")
    if say is None:
        pytest.skip("needs the macOS voice")
    path = folder / "caller.wav"
    subprocess.run([say, "-o", str(path), "--data-format=LEI16@16000", "I would like to book a table for two tonight."],
                   check=True, timeout=30, capture_output=True)
    import soundfile
    audio, rate = soundfile.read(path, dtype="int16")
    assert rate == 16_000
    return np.concatenate([np.zeros(8000, np.int16), audio, np.zeros(32000, np.int16)]).tobytes()


def stand_ins(partial: bool = False, final_after: float | None = 0.0):
    """Speech-to-text, reply model and voice. The speech-to-text finalizes `final_after` seconds after each stop of
    speech (None: never), after a partial transcript when `partial`."""
    from pipecat.frames.frames import (InterimTranscriptionFrame, LLMContextFrame, LLMFullResponseEndFrame,
                                       LLMFullResponseStartFrame, LLMTextFrame, TranscriptionFrame, TTSAudioRawFrame,
                                       TTSStartedFrame, TTSStoppedFrame, VADUserStoppedSpeakingFrame)
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    words = "book a table for two"

    class Ears(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            if isinstance(frame, VADUserStoppedSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
                if partial:
                    await self.push_frame(InterimTranscriptionFrame(words, "caller", ""))
                if final_after is not None:
                    self.create_task(self.finalize(), "finalize")

        async def finalize(self):
            await asyncio.sleep(final_after)
            await self.push_frame(TranscriptionFrame(words, "caller", "", finalized=True))

    class Writer(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMContextFrame):
                for made in (LLMFullResponseStartFrame(), LLMTextFrame(REPLY), LLMFullResponseEndFrame()):
                    await self.push_frame(made)
                return
            await self.push_frame(frame, direction)

    class Voice(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMTextFrame):
                tone = (np.sin(np.arange(8000) * 2 * np.pi * 220 / 16000) * 8000).astype(np.int16).tobytes()
                for made in (TTSStartedFrame(), TTSAudioRawFrame(tone, 16_000, 1), TTSStoppedFrame()):
                    await self.push_frame(made)
            await self.push_frame(frame, direction)

    return Ears(), Writer(), Voice()


async def call(settings: dict, audio: bytes, origin: str = ORIGIN, ears: dict | None = None, linger: float = 0.0):
    """Plays `audio` to the engine in real time, stopping `linger` seconds after the agent's answer; returns (events,
    agent audio bytes)."""
    from pipecat.workers.runner import WorkerRunner

    port, ready = free_port(), asyncio.Event()
    task = engine.build(settings, port, [ORIGIN], made=stand_ins(**(ears or {})), on_ready=ready.set)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(task)
    running = asyncio.create_task(runner.run())
    events, heard = [], bytearray()
    try:
        await asyncio.wait_for(ready.wait(), 30)
        async with websockets.connect(f"ws://127.0.0.1:{port}", origin=origin) as page:
            async def listen():
                async for message in page:
                    if isinstance(message, bytes):
                        heard.extend(message)
                    else:
                        events.append(json.loads(message))

            listening = asyncio.create_task(listen())
            for at in range(0, len(audio) // 1024 * 1024, 1024):
                await page.send(record(audio[at:at + 1024]))
                await asyncio.sleep(0.032)
            for _ in range(100):
                if any(event["type"] == "agent" for event in events):
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(linger)
            listening.cancel()
    finally:
        await task.cancel()
        await asyncio.wait_for(running, 30)
    return events, bytes(heard)


def test_a_caller_turn_is_read_by_cuewise_and_answered_in_the_agent_voice(tmp_path):
    audio = caller(tmp_path)
    events, heard = asyncio.run(call(config(), audio))
    assert events[0]["type"] == "engine" and events[0]["room_filter"] and events[0]["detector"].startswith("live")
    reads = [event for event in events if event["type"] == "reads"]
    assert sum(len(r["frames"]) for r in reads) == len(audio) // 1024
    found = [e for r in reads for e in r["events"]]
    kinds = [e["type"] for e in found]
    for kind in ("speech_start", "speech_end", "pause_read", "reply"):
        assert kind in kinds, kinds
    read = next(e for e in found if e["type"] == "pause_read")
    assert {"end_of_turn", "sentence_complete", "speaking_rate", "noise"} <= set(read["cue"])
    assert "will_continue" in read["cue"] and read["cue"]["inference_ms"] > 0
    said = [event["type"] for event in events if event["type"] in ("you", "agent")]
    assert said == ["you", "agent"]
    assert next(event for event in events if event["type"] == "you")["text"] == "book a table for two"
    answer = next(event for event in events if event["type"] == "agent")
    assert answer["text"] == REPLY and answer["response_ms"] >= answer["waited_ms"] >= 0
    assert len(heard) >= 16000 and len(heard) % 2 == 0


@pytest.mark.parametrize("final_after", [2.0, None], ids=["final late", "final lost"])
def test_the_agent_answers_at_cuewises_reply_from_the_partial_transcript_however_late_the_final(tmp_path, final_after):
    events, _ = asyncio.run(call(config(), caller(tmp_path), ears=dict(partial=True, final_after=final_after),
                                 linger=2.5))
    you = [event for event in events if event["type"] == "you"]
    assert [(event["text"], event["partial"]) for event in you] == [("book a table for two", True)]
    assert you[0]["hear_ms"] < 300
    assert [event["type"] for event in events if event["type"] in ("you", "agent")] == ["you", "agent"]


def test_a_malformed_message_is_dropped_and_records_keep_their_playing_flags():
    assert engine.records(b"\x00" * 100) is None
    assert engine.records(bytes([2]) + bytes(2048)) is None
    fields = engine.records(record(b"\x01\x00" * 512, playing=True) + record(bytes(1024)))
    assert fields["playing"] == (True, False) and len(fields["audio"]) == len(fields["reference"]) == 2048


def test_a_page_from_another_address_cannot_connect():
    with pytest.raises(websockets.exceptions.InvalidStatus):
        asyncio.run(call(config(), bytes(1024), origin="http://evil.example"))


@pytest.mark.parametrize("change, problem", [
    (lambda c: c["keys"].pop("elevenlabs"), "keys.elevenlabs"),
    (lambda c: c["keys"].pop("gemini"), "keys.gemini"),
    (lambda c: c["agent"].update(provider="other"), "agent.provider"),
    (lambda c: c.update(model="/nowhere.onnx"), "model"),
    (lambda c: c["keys"].update(vertex=dict(token="t")) or c["agent"].update(provider="vertex"), "keys.vertex"),
    (lambda c: c["cuewise"]["policy"].update(max_hold_ms=800), "hold"),
    (lambda c: c["cuewise"].update(pause_reads=[500, 200]), "pause_reads"),
    (lambda c: c["agent"].update(pace="yes"), "agent.pace"),
])
def test_settings_are_checked_without_quoting_keys(change, problem):
    settings = config()
    change(settings)
    with pytest.raises(ValueError, match=problem) as refused:
        engine.parse(json.dumps(settings))
    assert "sk_test" not in str(refused.value) and "AIza" not in str(refused.value)


def test_keys_never_reach_a_shown_text():
    scrub = engine.scrubber(config())
    assert scrub("failed sk_test_eleven_000000 and AIza_test_gemini_000000 and sk-other123456") == \
        "failed [key] and [key] and [key]"


@pytest.mark.parametrize("model, voice", [("eleven_v4", "ElevenLabsHttpTTSService"),
                                          ("eleven_v3", "ElevenLabsHttpTTSService"),
                                          ("eleven_flash_v2_5", "ElevenLabsTTSService")])
def test_v3_and_v4_voices_are_asked_by_streamed_request_since_the_speech_websocket_refuses_them(model, voice):
    import aiohttp

    async def chosen():
        async with aiohttp.ClientSession() as http:
            return type(engine.services(config(tts_model=model), http)[2]).__name__

    assert asyncio.run(chosen()) == voice
