"""Host loop of the microphone test console: 32 ms packets in, readable events out.

It follows docs/live-quickstart.md. Every packet goes to a detector (the model's own live stream when the file
has one). At a pause the model is read when the caller's silence reaches each scheduled time. The pending reply
deadline is the last read's `reply_after_ms`, measured from the end of speech, and speech cancels it. While the
agent plays, the detector schedules the overlap reads. Audio stays in memory, never in a file: eight seconds for
the model, and the last ninety so that agent mode can send a caller's turn to speech-to-text.
"""
from __future__ import annotations

import math

import numpy as np
from cuewise._streaming import Clock

FRAME = 512                 # samples in a packet: 32 ms at 16 kHz
PACKET = 2 * FRAME          # bytes in a packet of PCM16
WINDOW = 2 * 16_000 * 8     # bytes in the model's eight seconds
PAUSE_READS = (200, 500, 800, 1200)
OVERLAP_READS = (500, 800)
TAPE = 2 * 16_000 * 90      # bytes of caller audio kept for agent mode
PREROLL = 16_000 * 6 // 10  # samples kept before the detector reports a speech start
LONGEST_TURN = 16_000 * 30  # samples of one caller turn sent to speech-to-text
DETECTORS = ("adaptive", "legacy", "room", "basic")


class EnergyGate:
    """A plain loudness gate with the model detector's interface, for files without a voice detector."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.floor, self.speaking, self.on, self.off, self.samples = -60.0, False, 0, 0, 0

    def push(self, pcm: bytes, agent_audio: bytes | None = None) -> dict:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
        level = 10 * math.log10(float(np.mean(x * x)) + 1e-10)
        # The floor follows quiet packets quickly and loud ones slowly.
        self.floor += (0.2 if level < self.floor else 0.005) * (level - self.floor)
        loud = level > max(self.floor + 12.0, -50.0)
        self.samples += len(x)
        self.on = self.on + len(x) if loud else 0
        self.off = 0 if loud else self.off + len(x)
        event = None
        if not self.speaking and self.on >= 2 * FRAME:
            self.speaking, event = True, "speech_start"
        elif self.speaking and self.off >= 6 * FRAME:
            self.speaking, event = False, "speech_end"
        p = 1.0 if loud else 0.0
        return dict(probability=p, microphone_probability=p, playback_match=False, speaking=self.speaking,
                    event=event, at_ms=self.samples / 16, silence_ms=self.off / 16)


class PlaybackClock(Clock):
    """Keep the second read and later callers eligible after a vetoed stop."""
    veto = False

    def stop(self):
        if not self.veto:
            super().stop()


class LiveDetector:
    """The model's own live stream: its voice detector, and the timed overlap reads during playback."""

    def __init__(self, stream):
        self.stream = stream
        self.stream.clock = PlaybackClock(stream.reads)

    def reset(self):
        self.stream.reset()

    def push(self, mic: bytes, ref: bytes, agent_speaking: bool) -> list[dict]:
        return self.stream.push(mic, ref if agent_speaking else None, agent_speaking=agent_speaking)


class BasicDetector:
    """The same events for a file that cannot run the live stream: the model's voice detector when it has one,
    else a loudness gate, and overlap reads at fixed times after a speech start during playback."""

    def __init__(self, engine, reads=OVERLAP_READS):
        self.engine, self.reads = engine, tuple(reads)
        own = "voice_activity" in engine.skills
        self.vad = engine.vad() if own else EnergyGate()
        self.kind = "model voice detector, fixed-time reads" if own else "loudness gate, fixed-time reads"
        self.reset()

    def reset(self):
        self.vad.reset()
        self.samples, self.mic, self.ref, self.pending, self.active = 0, b"", b"", [], False

    def push(self, mic: bytes, ref: bytes, agent_speaking: bool) -> list[dict]:
        if agent_speaking != self.active:
            self.pending, self.active = [], agent_speaking
        out = self.vad.push(mic, ref if agent_speaking else None)
        self.samples += len(mic) // 2
        self.mic, self.ref = (self.mic + mic)[-WINDOW-PACKET:], (self.ref + ref)[-WINDOW-PACKET:]
        event = dict(probability=out["probability"], microphone_probability=out["microphone_probability"],
                     playback_match=out["playback_match"], speaking=out["speaking"], event=out["event"],
                     at_ms=self.samples / 16, silence_ms=out["silence_ms"],
                     action="ignore" if agent_speaking else "wait")
        if agent_speaking and out["event"] == "speech_start" and "barge_in" in self.engine.heads:
            onset = self.samples - 2 * FRAME
            self.pending = [(onset + ms * 16, onset, ms) for ms in self.reads]
        if self.pending and self.pending[0][0] <= self.samples:
            end, onset, ms = self.pending.pop(0)
            # The 500 ms read often lands inside a 32 ms packet. Exclude future samples.
            until = len(self.mic) - 2 * (self.samples - end)
            start = max(0, until - WINDOW)
            cue = self.engine.predict(self.mic[start:until], agent_audio=self.ref[start:until],
                                      agent_speaking=True, overlap_ms=ms)
            event.update(action=cue.action, cue=cue.as_dict(), onset_ms=onset / 16, read_ms=ms,
                         audio_end_ms=end / 16)
            if cue.action == "interrupt" and not getattr(self, "veto", False):
                self.pending = []
        return [event]


def make_detector(engine, kind: str = "adaptive", reads=OVERLAP_READS):
    """(detector, a line saying what runs). A file that cannot run the live stream gets the basic detector."""
    if kind not in DETECTORS:
        raise ValueError(f"detector must be one of {', '.join(DETECTORS)}")
    reason = "chosen"
    if kind != "basic":
        try:
            return LiveDetector(engine.live(reads=tuple(reads), detector=kind)), f"live stream ({kind})"
        except ValueError as error:
            reason = f"this file cannot run the live stream: {error}"
    basic = BasicDetector(engine, reads)
    return basic, f"{basic.kind} ({reason})"


class ConsoleSession:
    """One test call. `push` takes one packet per channel and returns (frames, events)."""

    def __init__(self, engine, detector, pause_reads=PAUSE_READS, raw_echo_when_silent: bool = False,
                 *, retain_turns=True, suppressor=None):
        self.engine, self.detector = engine, detector
        self.suppressor = suppressor
        self.retain_turns = retain_turns
        self.pause_reads, self.raw_echo = tuple(pause_reads), raw_echo_when_silent
        self.reset()

    def reset(self):
        self.detector.reset()
        if self.suppressor is not None:
            self.suppressor.reset()
        self.mic, self.pause, self.playing = b"", None, False
        self.tape, self.tape_from, self.samples = bytearray(), 0, 0
        self.turns, self.turn_id, self.turn_from, self.over_agent = {}, 0, None, False
        self.commits = {}
        self.boundary, self.interrupted, self.overlap_end, self.overlap_from = 0, False, None, None

    def push(self, mic: bytes, ref: bytes, agent_speaking: bool, took_floor: bool = False,
             *, transcription: bytes | None = None, veto=False) -> tuple[list[list], list[dict]]:
        if len(mic) != PACKET or len(ref) != PACKET or (transcription is not None and len(transcription) != PACKET):
            raise ValueError(f"send {FRAME} samples of PCM16 on each channel")
        if took_floor:
            self._take_floor()
        self.mic = (self.mic + mic)[-WINDOW:]
        if self.retain_turns:
            self.tape += mic if transcription is None else transcription
        self.samples += FRAME
        if len(self.tape) > TAPE + TAPE // 9:   # cut in ten-second steps, not on every packet
            cut = len(self.tape) - TAPE
            del self.tape[:cut]
            self.tape_from += cut // 2
        frames, events = [], []
        if isinstance(self.detector, LiveDetector):
            self.detector.stream.clock.veto = veto
        elif isinstance(self.detector, BasicDetector):
            self.detector.veto = veto
        for e in self.detector.push(mic, ref, agent_speaking):
            t = e["at_ms"]
            frames.append([t, round(e["probability"], 3), round(e["microphone_probability"], 3),
                           bool(e["speaking"]), agent_speaking, bool(e.get("playback_match"))])
            if agent_speaking != self.playing:
                # A pause decision never spans a playback boundary.
                self.playing, self.pause, self.over_agent = agent_speaking, None, False
                self.boundary = self.samples - FRAME
                if agent_speaking or not self.interrupted:
                    # A greeting may have cancelled a pending pause. Its old
                    # start must not pull the entire greeting into the next STT request.
                    self.turn_from = None
                elif not e["speaking"]:
                    self.pause = dict(ended=self.overlap_end or t, reads=list(self.pause_reads),
                                      deadline=None, replied=False, rearm=t + 96)
                self.interrupted, self.overlap_end = False, None
                events.append(dict(type="agent_start" if agent_speaking else "agent_end", t=t))
            if e["event"] == "speech_start":
                if self.pause and not self.pause["replied"]:
                    events.append(dict(type="resumed", t=t, silence_ms=t - self.pause["ended"]))
                self.pause = None
                if self.turn_from is None:
                    self.turn_from = max(self.boundary, self.tape_from, self.samples - PREROLL)
                    self.over_agent = agent_speaking
                if agent_speaking:
                    self.overlap_from = self.samples - FRAME
                self.overlap_end = None
                events.append(dict(type="speech_start", t=t, during_playback=agent_speaking))
            elif e["event"] == "speech_end":
                events.append(dict(type="speech_end", t=t, ended_ms=t - e["silence_ms"],
                                   during_playback=agent_speaking))
                if agent_speaking:
                    self.overlap_end = t - e["silence_ms"]
                if agent_speaking and self.over_agent and not self.interrupted:
                    # Speech over the agent that was not an interruption is not the start of a caller turn.
                    self.turn_from, self.over_agent = None, False
                if not agent_speaking and self.turn_from is not None:
                    self.pause = dict(ended=t - e["silence_ms"], reads=list(self.pause_reads), deadline=None,
                                      replied=False)
            if "cue" in e:
                events.extend(self._overlap(e, t, veto))
            if self.pause and not self.pause["replied"] and not agent_speaking:
                events.extend(self._pause(t))
        return frames, events

    def _take_floor(self):
        """The host stopped the agent because the caller's own words came through over it, as Pipecat's words rule
        does. What they said over the agent opens their turn, exactly as after an interruption the model detected."""
        if not self.playing or self.interrupted:
            return
        self.over_agent, self.interrupted = False, True
        if self.turn_from is None:
            onset = self.overlap_from if self.overlap_from is not None else self.samples - 2 * PREROLL
            self.turn_from = max(self.tape_from, self.boundary, onset - 1600)

    def _overlap(self, e: dict, t: float, veto=False) -> list[dict]:
        cue, policy = e["cue"], self.engine.policy
        if veto and e["action"] == "interrupt":
            reason = "too little nearby speech"
            e = dict(e, action="ignore")
        elif e["action"] == "interrupt":
            reason = "caller takes the floor"
        elif cue.get("echo", 0.0) >= policy.echo_threshold:
            reason = "the agent's own voice (echo)"
        else:
            reason = "below the interruption threshold"
        read = dict(type="overlap_read", t=t, read_ms=e["read_ms"], onset_ms=e["onset_ms"], action=e["action"],
                    reason=reason, cue=cue)
        if e["action"] != "interrupt":
            return [read]
        self.over_agent = False
        self.interrupted = True
        # A short interruption may already have ended before the 500/800 ms read.
        self.turn_from = max(self.tape_from, self.boundary, int(e["onset_ms"] * 16) - 1600)
        return [read, dict(type="interrupt", t=t, onset_ms=e["onset_ms"], after_ms=t - e["onset_ms"])]

    def _pause(self, t: float) -> list[dict]:
        pause, events = self.pause, []
        silence = t - pause["ended"]
        timeout = self.engine.policy.timeout_ms
        if t < pause.get("rearm", 0):
            return events
        if timeout and (pause["deadline"] is None or pause["deadline"] > timeout):
            pause["deadline"] = timeout
        # Fire the earlier deadline even when a later read falls in this packet.
        if (pause["deadline"] is not None and silence >= pause["deadline"]
                and (not pause["reads"] or pause["deadline"] <= pause["reads"][0])):
            pause["reads"].clear()
        if pause["reads"] and silence >= pause["reads"][0]:
            scheduled = pause["reads"].pop(0)
            cue = self.engine.predict(self.mic, silence_ms=silence, raw_echo_when_silent=self.raw_echo)
            pause["deadline"] = cue.reply_after_ms
            if timeout and (pause["deadline"] is None or pause["deadline"] > timeout):
                pause["deadline"] = timeout
            events.append(dict(type="pause_read", t=t, scheduled_ms=scheduled, silence_ms=silence,
                               action=cue.action, cue=cue.as_dict()))
            if cue.action == "end_turn":
                pause["replied"] = True
                reason = "hard timeout" if timeout and silence >= timeout else "score and silence"
                events.append(dict(type="reply", t=t, waited_ms=silence, reason=reason, turn=self._close_turn()))
                return events
        if pause["deadline"] is not None and silence >= pause["deadline"]:
            pause["replied"] = True
            reason = "hard timeout" if timeout and pause["deadline"] >= timeout else "reply deadline reached"
            events.append(dict(type="reply", t=t, waited_ms=silence, reason=reason, deadline_ms=pause["deadline"],
                               turn=self._close_turn()))
        return events

    def _close_turn(self) -> int:
        """Number the caller turn that this reply answers and remember where its audio lies."""
        # Without a known start (the call's settings changed mid-sentence) the last ten seconds are taken.
        start = self.samples - 160_000 if self.turn_from is None else self.turn_from
        self.turn_id += 1
        end = min(self.samples, round(self.pause["ended"] * 16) + 4 * FRAME)
        self.turns[self.turn_id] = (max(start, self.tape_from, end - LONGEST_TURN), end)
        self.boundary = end
        self.turns.pop(self.turn_id - 16, None)
        self.commits[self.turn_id] = self.samples
        self.commits.pop(self.turn_id - 16, None)
        self.turn_from, self.over_agent = None, False
        return self.turn_id

    def streamed_audio(self, turn, samples):
        """Exactly the frames the browser streamed for this turn, and how many of them came before the turn began:
        the page's transcript connection runs for the whole call, so its audio may start in the silence before."""
        if not self.retain_turns or turn not in self.commits:
            raise LookupError("missing turn")
        end, start = self.commits[turn], self.turns[turn][0]
        if type(samples) is not int or not 0 < samples or samples % FRAME or end - samples < self.tape_from:
            raise ValueError("inconsistent streamed audio length")
        stop = 2 * (end - self.tape_from)
        return bytes(self.tape[stop - 2 * samples:stop]), max(0, start - (end - samples))

    def turn_audio(self, first: int, last: int) -> bytes:
        """PCM16 from the start of turn `first` to the end of turn `last`: one turn, or a reply the caller talked
        through together with what they said next."""
        if not self.retain_turns:
            raise ValueError("Observe mode does not keep caller turns")
        if first not in self.turns or last not in self.turns or first > last:
            raise LookupError("that turn's audio is no longer kept")
        # Keep the words of a cancelled turn, without replaying the wall-clock
        # gap (which can contain seconds of silence or agent playback).
        pieces = []
        for turn in range(first, last + 1):
            start, end = self.turns[turn]
            if start < self.tape_from:
                raise LookupError("that turn's audio has expired")
            pieces.append(self.tape[2 * (start - self.tape_from):2 * (end - self.tape_from)])
        return b"".join(pieces)[-2 * LONGEST_TURN:]
