"""The host loop of docs/live-quickstart.md: 32 ms packets of a call in, readable turn-taking events out.

Every packet goes to a detector (the model's own live stream when the file has one). At a pause the model is read
when the caller's silence reaches each scheduled time. The pending reply deadline is the last read's
`reply_after_ms`, measured from the end of speech, and speech cancels it. While the agent plays, the detector
schedules the overlap reads, which tell a real interruption from an acknowledgement or the agent's own echo.

    host = Host(model, *make_detector(model)[:1])
    frames, events = host.push(mic_packet, played_packet, agent_speaking)

Events: speech_start, speech_end, resumed, pause_read, reply, agent_start, agent_end, overlap_read, interrupt, and
caller_turn when the agent's audio ends while the caller is talking (their speech then opens their turn).
"""
from __future__ import annotations

import math

import numpy as np

FRAME = 512                 # samples in a packet: 32 ms at 16 kHz
PACKET = 2 * FRAME          # bytes in a packet of PCM16
WINDOW = 2 * 16_000 * 8     # bytes in the model's eight seconds
PAUSE_READS = (200, 500, 800, 1200)
OVERLAP_READS = (500, 800)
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


class LiveDetector:
    """The model's own live stream: its voice detector, and the timed overlap reads during playback."""

    def __init__(self, stream):
        self.stream = stream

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
            if cue.action == "interrupt":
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


class Host:
    """One call. `push` takes one packet per channel (the caller's microphone, and what the agent played over the
    same 32 ms) and returns (frames, events): a row per packet for plotting, and the turn-taking events."""

    def __init__(self, engine, detector, pause_reads=PAUSE_READS, raw_echo_when_silent: bool = False):
        self.engine, self.detector = engine, detector
        self.pause_reads, self.raw_echo = tuple(pause_reads), raw_echo_when_silent
        self.reset()

    def reset(self):
        self.detector.reset()
        self.mic, self.pause, self.playing, self.speaking = b"", None, False, False
        self.turn_id, self.caller_turn, self.over_agent = 0, False, False
        self.interrupted, self.overlap_end, self.onset_ms = False, None, None

    def push(self, mic: bytes, ref: bytes, agent_speaking: bool) -> tuple[list[list], list[dict]]:
        if len(mic) != PACKET or len(ref) != PACKET:
            raise ValueError(f"send {FRAME} samples of PCM16 on each channel")
        self.mic = (self.mic + mic)[-WINDOW:]
        frames, events = [], []
        for e in self.detector.push(mic, ref, agent_speaking):
            t = e["at_ms"]
            frames.append([t, round(e["probability"], 3), round(e["microphone_probability"], 3),
                           bool(e["speaking"]), agent_speaking, bool(e.get("playback_match"))])
            if agent_speaking != self.playing:
                events.extend(self._playback(agent_speaking, e, t))
            self.speaking = bool(e["speaking"])
            if e["event"] == "speech_start":
                if self.pause and not self.pause["replied"]:
                    events.append(dict(type="resumed", t=t, silence_ms=t - self.pause["ended"]))
                self.pause = None
                if not self.caller_turn:
                    self.caller_turn, self.over_agent = True, agent_speaking
                if agent_speaking:
                    self.onset_ms = t
                self.overlap_end = None
                events.append(dict(type="speech_start", t=t, during_playback=agent_speaking))
            elif e["event"] == "speech_end":
                events.append(dict(type="speech_end", t=t, ended_ms=t - e["silence_ms"],
                                   during_playback=agent_speaking))
                if agent_speaking:
                    self.overlap_end = t - e["silence_ms"]
                if agent_speaking and self.over_agent and not self.interrupted:
                    # Speech over the agent that was not an interruption is not the start of a caller turn.
                    self.caller_turn, self.over_agent = False, False
                if not agent_speaking and self.caller_turn:
                    self.pause = dict(ended=t - e["silence_ms"], reads=list(self.pause_reads), deadline=None,
                                      replied=False)
            if "cue" in e:
                events.extend(self._overlap(e, t))
            if self.pause and not self.pause["replied"] and not agent_speaking:
                events.extend(self._pause(t))
        return frames, events

    def _playback(self, agent_speaking: bool, e: dict, t: float) -> list[dict]:
        """A pause decision never spans a playback boundary."""
        events = [dict(type="agent_start" if agent_speaking else "agent_end", t=t)]
        talking = bool(e["speaking"])
        self.pause = None
        if not agent_speaking and self.interrupted and not talking:
            self.pause = dict(ended=self.overlap_end or t, reads=list(self.pause_reads), deadline=None,
                              replied=False, rearm=t + 96)
        elif not agent_speaking and talking and not self.interrupted:
            # The agent finished while the caller was already talking: what they are saying is their turn.
            self.caller_turn = True
            events.append(dict(type="caller_turn", t=t, onset_ms=self.onset_ms if self.onset_ms is not None else t))
        elif agent_speaking or not self.interrupted:
            self.caller_turn = False
        self.playing, self.over_agent = agent_speaking, False
        self.interrupted, self.overlap_end = False, None
        return events

    def _overlap(self, e: dict, t: float) -> list[dict]:
        cue, policy = e["cue"], self.engine.policy
        if e["action"] == "interrupt":
            reason = "caller takes the floor"
        elif cue.get("echo", 0.0) >= policy.echo_threshold:
            reason = "the agent's own voice (echo)"
        elif cue.get("backchannel", 0.0) >= max(cue.get("barge_in", 0.0), 0.5):
            reason = "an acknowledgement"
        else:
            reason = "below the interruption threshold"
        read = dict(type="overlap_read", t=t, read_ms=e["read_ms"], onset_ms=e["onset_ms"], action=e["action"],
                    reason=reason, cue=cue)
        if e["action"] != "interrupt":
            return [read]
        self.over_agent = False
        self.interrupted = self.caller_turn = True
        return [read, dict(type="interrupt", t=t, onset_ms=e["onset_ms"], after_ms=t - e["onset_ms"],
                           speaking=self.speaking)]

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
        self.turn_id += 1
        self.caller_turn, self.over_agent = False, False
        return self.turn_id
