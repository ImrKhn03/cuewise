"""Causal speech starts and timed overlap reads for one voice call.

Only PCM reaches this object. The caller onset is estimated internally. Treat a
returned interrupt as a shadow decision until validated on the host's audio.
"""
from __future__ import annotations

import numpy as np

from ._acoustics import RING, Room
from ._streaming import Clock, FRAME, READS, score
from .languages import shortlist
from .runtime import WINDOW

_KEEP = 2 * (WINDOW + FRAME)
_SILENCE = bytes(1024*2)


class LiveStream:
    """One independent call. Feed contiguous, aligned 16 kHz PCM16 LE packets."""

    def __init__(self, model, *, reads=READS, detector="adaptive", languages=None, turn_profile=None):
        if detector not in ("adaptive", "legacy", "room"):
            raise ValueError("unknown playback detector")
        if not model.hears_agent or "voice_activity" not in model.skills or "barge_in" not in model.heads:
            raise ValueError("live playback requires a Full model with VAD")
        if detector == "adaptive" and getattr(model, "_room_weights", None) is None:
            raise ValueError("adaptive playback requires the live acoustic weights")
        self.model = model
        self.languages = shortlist(model.languages, languages) if languages is not None else None
        self.turn_profile = model._profile(turn_profile) if turn_profile is not None else None
        self.detector = detector
        self.reads = tuple(reads)
        self.clock = Clock(self.reads)
        self.room = Room()
        self.vad = model.vad(room_guard=detector == "room")
        self.reset()

    def reset(self):
        """Discard call audio, pending decisions and all adaptation state."""
        self.clock.samples = 0
        self.clock.reset()
        self.room.reset()
        self.vad.reset()
        self._mic = self._ref = self._tail = self._played = b""
        self._pending_mic = self._pending_ref = b""
        self._active = False

    def prime(self, pcm: bytes, agent_audio: bytes | None = None):
        """Supply up to eight seconds of prior context before the first live packet."""
        if self.clock.samples or self._mic or self._pending_mic:
            raise ValueError("prime only an empty stream")
        self._check(pcm, agent_audio, WINDOW)
        self._mic = pcm
        self._ref = agent_audio if agent_audio is not None else bytes(len(pcm))

    @staticmethod
    def _check(pcm, playback, limit):
        if not isinstance(pcm, bytes) or not 0 < len(pcm) <= 2*limit or len(pcm) % 2:
            raise ValueError(f"send 1 to {limit} samples of mono 16 kHz PCM16")
        if playback is not None and (not isinstance(playback, bytes) or len(playback) != len(pcm)):
            raise ValueError("supply a matching playback packet")

    def _append(self, mic, ref):
        self._mic = (self._mic + mic)[-_KEEP:]
        self._ref = (self._ref + ref)[-_KEEP:]

    def _transition(self, active):
        if active != self._active:
            # Never complete a frame or a scheduled read across a playback boundary.
            self._append(self._pending_mic, self._pending_ref)
            self.clock.samples += len(self._pending_mic)//2
            self._pending_mic = self._pending_ref = b""
            self.clock.reset()
            self.room.reset()
            self.vad.reset()
            self._tail = self._played = b""
            self._active = active

    def _packet(self, pcm, reference):
        self._append(pcm, reference)
        observation = None
        if self.detector == "adaptive" and self._active:
            self._tail = (self._tail + pcm)[-2*RING:]
            self._played = (self._played + reference)[-2*RING:]
            mic = self.model.voice_activity(self._tail)
            values = self.room.observe(self._tail, self._played)
            near = score(values, self.model._room_weights)
            observation = np.empty(len(values) + 1, dtype=np.float32)
            observation[0], observation[1:] = mic, values
        else:
            output = self.vad.push(pcm, reference if self._active else None)
            mic = output["microphone_probability"]
            near = 0. if output["playback_match"] else 1.
        event, due = self.clock.advance(mic, near, active=self._active, observation=observation)
        event["action"] = "ignore" if self._active else "wait"
        if due is None:
            return event
        end, start, delay = due
        # The packet clock can cross the 500 ms read by up to one packet.
        # Supply only the audio available at the exact estimated deadline.
        skip = 2*(self.clock.samples - end)
        def history(buf):
            stop = len(buf)-skip
            return buf[max(0,stop-2*WINDOW):stop]
        x, y = history(self._mic), history(self._ref)
        if self.detector == "adaptive":
            cue = self.model._predict_live(x, y, delay, self.clock.history(end), self.languages, self.turn_profile)
        else:
            cue = self.model.predict(x, agent_audio=y, agent_speaking=True, overlap_ms=delay,
                                     languages=self.languages, turn_profile=self.turn_profile)
        event.update(action=cue.action, cue=cue.as_dict(), onset_ms=start/16,
                     read_ms=delay, audio_end_ms=end/16)
        if cue.action == "interrupt":
            self.clock.stop()
        return event

    def push(self, pcm: bytes, agent_audio: bytes | None = None, *, agent_speaking: bool = False):
        """Consume 1–1024 samples per channel and return zero to two 32 ms events.

        During playback, agent_audio must be the synchronized audio rendered by
        the speaker. A silent playback packet is valid. A stop is emitted once
        per continuous playback period. Set agent_speaking=False upon playback
        ending to cancel any pending read and rearm the stream.
        """
        self._check(pcm, agent_audio, 1024)
        if type(agent_speaking) is not bool:
            raise ValueError("agent_speaking must be a boolean")
        if agent_speaking and agent_audio is None:
            raise ValueError("aligned agent_audio is required during playback")
        self._transition(agent_speaking)
        self._pending_mic += pcm
        self._pending_ref += agent_audio if agent_audio is not None else _SILENCE[:len(pcm)]
        events = []
        while len(self._pending_mic) >= 2*FRAME:
            x, self._pending_mic = self._pending_mic[:2*FRAME], self._pending_mic[2*FRAME:]
            y, self._pending_ref = self._pending_ref[:2*FRAME], self._pending_ref[2*FRAME:]
            events.append(self._packet(x, y))
        return events
