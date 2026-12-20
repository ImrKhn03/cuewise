"""Pipecat integration: a drop-in replacement for Smart Turn in the user aggregator.

    from cuewise.integrations.pipecat import CuewiseTurnAnalyzer
    params = LLMUserAggregatorParams(turn_analyzer=CuewiseTurnAnalyzer(), ...)

Pipecat's `BaseSmartTurn` collects the caller's audio, and calls `_predict_endpoint` when its VAD sees a pause.
Cuewise uses the finish score and elapsed silence by default. An explicitly configured continuation hold
reports an incomplete turn. With a policy that counts silence (`silence_slope`), the turn ends once the silence has lasted as
long as the score asks for, instead of only at Pipecat's own limit (`stop_secs`).

Pipecat asks once at each pause, so a Cuewise model file is loaded with the reply settings it carries for that
(`Cuewise.load(one_read=True)`). It asks when its voice activity detector reports "stopped speaking", which is
`VADParams.stop_secs` into the silence, and counts silence only from there on: `vad_stop_secs` is that head start
(Pipecat's default; pass your own if you changed the detector's), so the policy counts the caller's whole silence.

`CuewiseTurnProcessor` goes further: Cuewise takes over the caller's turns, with every skill the file has. Put it right
after the transport's input, before speech-to-text, and give the user aggregator Pipecat's external turn strategies:

    turns = CuewiseTurnProcessor(Cuewise.load("full"), interruptions=True)
    user = LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies())   # no vad_analyzer
    Pipeline([transport.input(), turns, stt, CuewiseTranscriptFinalizer(), aggregators.user(), llm, tts,
              transport.output(), aggregators.assistant()])

It runs the host loop of `cuewise.host` on every 32 ms of audio: the model's own speech detector in place of Silero,
the pause reads and their reply time, and, while the agent talks, the overlap reads that tell a real interruption from
an acknowledgement or the agent's own echo. Only a real interruption stops the agent. Speech-to-text hears the
caller's turns, cleaned by the room filter when the file has one, and silence while the agent talks unless the caller
takes the floor. `pace` can turn the caller's speaking rate into a voice speed update. Each stretch of audio yields a
`CuewiseEventsFrame` with every read, for observers. A transport that knows what it played sends `CuewiseAudioFrame`s;
plain audio frames work too, with the bot's speaking frames as playback and no echo reference.

`CuewiseTranscriptFinalizer` makes the reply as quick as the decision: at Cuewise's reply, the words heard so far become
the turn's final transcript, instead of Pipecat waiting for the speech-to-text service to finalize them.
"""
from __future__ import annotations

import asyncio
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn
from pipecat.audio.vad.vad_analyzer import VAD_STOP_SECS
from pipecat.frames.frames import (BotStartedSpeakingFrame, BotStoppedSpeakingFrame, Frame, InputAudioRawFrame,
                                   InterimTranscriptionFrame, ProposedUserStartedSpeakingFrame,
                                   ProposedUserStoppedSpeakingFrame, SystemFrame, TranscriptionFinalizedFrame,
                                   TranscriptionFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from ..host import FRAME, OVERLAP_READS, PACKET, PAUSE_READS, Host, make_detector
from ..policy import Policy
from ..runtime import Cuewise
from ..settings import pace_speed
from ..suppression import NoiseSuppression

RATE = 16_000
PREROLL_MS = 300            # caller audio kept before a speech start that the agent's playback held back
HELD_PACKETS = 250          # eight seconds of held caller audio
SILENT = bytes(PACKET)


class CuewiseTurnAnalyzer(BaseSmartTurn):
    def __init__(self, *, model: str | os.PathLike = "smart-turn-v3.2", policy: Policy | str | os.PathLike | None = None,
                 cache_dir: str | os.PathLike | None = None, cuewise: Cuewise | None = None,
                 vad_stop_secs: float = VAD_STOP_SECS, **kwargs):
        super().__init__(**kwargs)
        if not 0.0 <= vad_stop_secs <= 5.0:
            raise ValueError(f"vad_stop_secs must be between 0 and 5, got {vad_stop_secs}")
        self._cuewise = cuewise or Cuewise.load(model, policy=policy, cache_dir=cache_dir, one_read=True)
        self._heard_ms = vad_stop_secs * 1000

    @property
    def cuewise(self) -> Cuewise:
        return self._cuewise

    def append_audio(self, buffer: bytes, is_speech: bool):
        if is_speech:  # the caller speaks again: back to Pipecat's own limit on silence
            self._stop_ms = self._params.stop_secs * 1000
        return super().append_audio(buffer, is_speech)

    def _predict_endpoint(self, audio_array: np.ndarray) -> dict[str, Any]:
        counted = self._silence_ms               # Pipecat counts silence from its detector's "stopped speaking" on
        silence_ms = counted + self._heard_ms    # the caller's silence so far
        cue = self._cuewise.predict(audio_array, self.sample_rate or 16_000, silence_ms=silence_ms)
        if cue.reply_after_ms is not None:
            self._stop_ms = min(self._params.stop_secs * 1000, max(cue.reply_after_ms - self._heard_ms, counted))
        return {"prediction": 1 if cue.action == "end_turn" else 0, "probability": cue.end_of_turn or 0.0}


@dataclass
class CuewiseAudioFrame(InputAudioRawFrame):
    """16 kHz mono microphone audio, a whole number of 32 ms packets, with what the agent played over the same samples
    (`reference`) and whether it was playing during each packet (`playing`). The echo read compares the two."""
    reference: bytes = b""
    playing: tuple[bool, ...] = ()


@dataclass
class CuewiseEventsFrame(SystemFrame):
    """What Cuewise made of one audio frame: a row per 32 ms packet (time in ms, speech probability, microphone
    probability, speaking, agent playing, playback match) and the turn-taking events of `cuewise.host`."""
    rows: list = field(default_factory=list)
    events: list = field(default_factory=list)


class CuewiseTurnProcessor(FrameProcessor):
    """Cuewise decides when the caller starts, finishes and interrupts (see the module's notes)."""

    def __init__(self, cuewise: Cuewise, *, pause_reads=PAUSE_READS, overlap_reads=OVERLAP_READS,
                 detector: str = "adaptive", raw_echo_when_silent: bool = False, interruptions: bool = True,
                 room_filter: bool = True, pace: Callable[[float], Frame | None] | None = None, **kwargs):
        super().__init__(**kwargs)
        made, self.detector = make_detector(cuewise, detector, overlap_reads)
        self._host = Host(cuewise, made, pause_reads, raw_echo_when_silent)
        self._filter = None
        if room_filter:
            try:
                self._filter = NoiseSuppression(cuewise)
            except ValueError:
                pass
        self._interruptions, self._pace, self._speed = interruptions, pace, 1.0
        self._bot_speaking = self._vad_open = self._turn_open = False
        self._pending = b""
        self._held: deque[tuple[float, bytes]] = deque(maxlen=HELD_PACKETS)

    @property
    def room_filter(self) -> bool:
        return self._filter is not None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, CuewiseAudioFrame):
            await self._listen(frame.audio, frame.reference, frame.playing)
        elif isinstance(frame, InputAudioRawFrame):
            if frame.sample_rate != RATE or frame.num_channels != 1:
                raise ValueError("Cuewise needs 16 kHz mono input audio (audio_in_sample_rate=16000)")
            joined = self._pending + frame.audio
            whole = len(joined) // PACKET * PACKET
            self._pending = joined[whole:]
            if whole:
                await self._listen(joined[:whole], bytes(whole), (self._bot_speaking,) * (whole // PACKET))
        else:
            if isinstance(frame, BotStartedSpeakingFrame):
                self._bot_speaking = True
            elif isinstance(frame, BotStoppedSpeakingFrame):
                self._bot_speaking = False
            await self.push_frame(frame, direction)

    def _run(self, mic: bytes, ref: bytes, playing) -> list[tuple[bytes, list, list]]:
        """The model's work for one frame, off the event loop: per packet (cleaned audio, rows, events)."""
        out = []
        for i in range(0, len(mic), PACKET):
            m, r, now = mic[i:i + PACKET], ref[i:i + PACKET], bool(playing[i // PACKET])
            clean = self._filter.push(m, r)[0] if self._filter is not None else m
            rows, events = self._host.push(m, r, now)
            out.append((clean, rows, events))
        return out

    async def _listen(self, mic: bytes, ref: bytes, playing):
        if not mic or len(mic) % PACKET or len(ref) != len(mic) or len(playing) != len(mic) // PACKET:
            raise ValueError(f"send whole packets of {FRAME} samples with a reference and a playing flag for each")
        rows, events = [], []
        for (clean, packet_rows, packet_events), now in zip(await asyncio.to_thread(self._run, mic, ref, playing),
                                                            playing):
            if any(event["type"] == "agent_start" for event in packet_events):
                self._held.clear()
            held = now and not self._turn_open
            if held:
                self._held.append((packet_rows[-1][0], clean))
            for event in packet_events:
                await self._act(event)
            if not held:
                await self._hear(clean)
            elif not self._turn_open:
                await self._hear(SILENT)
            rows += packet_rows
            events += packet_events
        await self.push_frame(CuewiseEventsFrame(rows=rows, events=events))

    async def _hear(self, pcm: bytes):
        await self.push_frame(InputAudioRawFrame(audio=pcm, sample_rate=RATE, num_channels=1))

    async def _open_turn(self, onset_ms: float | None = None):
        if onset_ms is not None:
            while self._held:
                t, pcm = self._held.popleft()
                if t >= onset_ms - PREROLL_MS:
                    await self._hear(pcm)
        if not self._vad_open:
            self._vad_open = True
            await self.push_frame(VADUserStartedSpeakingFrame())
        if not self._turn_open:
            self._turn_open = True
            await self.push_frame(ProposedUserStartedSpeakingFrame())

    async def _speech_ended(self, ended_after_ms: float = 0.0):
        if self._vad_open:
            self._vad_open = False
            await self.push_frame(VADUserStoppedSpeakingFrame(stop_secs=ended_after_ms / 1000))

    async def _act(self, event: dict):
        kind = event["type"]
        if kind == "speech_start" and not event["during_playback"]:
            await self._open_turn()
        elif kind == "speech_end":
            await self._speech_ended(event["t"] - event["ended_ms"])
        elif kind == "interrupt" and self._interruptions:
            await self._open_turn(event["onset_ms"])
            if not event["speaking"]:
                await self._speech_ended()
        elif kind == "caller_turn":
            await self._open_turn(event["onset_ms"])
        elif kind == "reply":
            await self._speech_ended()
            self._turn_open = False
            await self.push_frame(ProposedUserStoppedSpeakingFrame())
        elif kind == "pause_read" and self._pace is not None:
            speed = pace_speed(event["cue"].get("speaking_rate"))
            if "speaking_rate" in event["cue"] and abs(speed - self._speed) >= 0.03:
                self._speed = speed
                update = self._pace(speed)
                if update is not None:
                    await self.push_frame(update)


class CuewiseTranscriptFinalizer(FrameProcessor):
    """Put it right after speech-to-text, before the user aggregator. Pipecat ends a turn only once the speech-to-text
    service has finalized its text, a few hundred milliseconds after Cuewise's reply, and never when that final is
    lost. Here the latest partial transcript becomes the final at the reply itself, and the service's own final for
    the same speech is dropped when it comes. A partial heard after an already final transcript only confirms the turn.
    It relies on the service finalizing after `VADUserStoppedSpeakingFrame`, as ElevenLabs' realtime service does."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._partial: InterimTranscriptionFrame | None = None
        self._final_in = True        # the speech before the last stop has its final transcript
        self._drop_final = False     # its final is still to come, and was answered from the partial

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, InterimTranscriptionFrame) and frame.text.strip():
                self._partial = frame
            elif isinstance(frame, TranscriptionFrame):
                self._partial, self._final_in = None, True
                if self._drop_final:
                    self._drop_final = False
                    return
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                self._final_in, self._drop_final = False, False
        await self.push_frame(frame, direction)
        if isinstance(frame, ProposedUserStoppedSpeakingFrame) and self._partial is not None:
            heard, self._partial = self._partial, None
            if self._final_in:
                await self.push_frame(TranscriptionFinalizedFrame())
            else:
                self._drop_final = True
                await self.push_frame(TranscriptionFrame(heard.text, heard.user_id, heard.timestamp, heard.language,
                                                         result={"cuewise": "partial"}, finalized=True))
