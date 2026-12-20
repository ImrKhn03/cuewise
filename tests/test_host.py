"""The SDK host loop on a scripted detector: pause reads, reply deadlines, overlap reads and playback boundaries."""
from unittest.mock import Mock

import numpy as np
import pytest

from cuewise import Cue, Policy
from cuewise import host as host_module
from cuewise.host import PACKET, Host

QUIET = bytes(PACKET)


class FakeDetector:
    """A voice detector driven by a script of voiced packets, with the live stream's timing: a start after two
    voiced packets, an end after three quiet ones."""

    def __init__(self, voiced, overlap=None):
        self.voiced, self.overlap = voiced, overlap or {}
        self.reset()

    def reset(self):
        self.i = self.on = self.off = 0
        self.speaking = False

    def push(self, mic, ref, agent_speaking):
        voiced = self.voiced[self.i] if self.i < len(self.voiced) else False
        self.i += 1
        self.on = self.on + 512 if voiced else 0
        self.off = 0 if voiced else self.off + 512
        event = None
        if not self.speaking and self.on >= 1024:
            self.speaking, event = True, "speech_start"
        elif self.speaking and self.off >= 1536:
            self.speaking, event = False, "speech_end"
        out = dict(probability=float(voiced), microphone_probability=float(voiced), playback_match=False,
                   speaking=self.speaking, event=event, at_ms=self.i * 32.0, silence_ms=self.off / 16,
                   action="ignore" if agent_speaking else "wait")
        out.update(self.overlap.get(self.i, {}))
        return [out]


class FakeEngine:
    heads = ("end_of_turn", "will_continue", "barge_in", "backchannel", "echo")
    skills = ()

    def __init__(self, cues=(), policy=None):
        self.policy = policy or Policy(end_of_turn_threshold=0.8, silence_slope=3.0, reply_timeout_ms=1500)
        self.cues, self.calls = list(cues), []

    def predict(self, audio, **options):
        self.calls.append(options)
        return self.cues.pop(0)


def run(engine, voiced, packets, agent: bool | list[bool] = False, overlap=None, **options):
    """`agent` is the playback flag for every packet, or a list of flags, one per packet."""
    host = Host(engine, FakeDetector(voiced, overlap), **options)
    playing = agent if isinstance(agent, list) else [agent] * packets
    events = []
    for i in range(packets):
        events += host.push(QUIET, QUIET, playing[i] if i < len(playing) else False)[1]
    return events


def of(events, kind):
    return [e for e in events if e["type"] == kind]


def overlap_read(action, **cue):
    return dict(action=action, cue=dict(cue, action=action), onset_ms=128.0, read_ms=500, audio_end_ms=628.0)


def test_a_pause_is_read_at_each_scheduled_silence_counted_from_the_end_of_speech():
    engine = FakeEngine([Cue(end_of_turn=0.1, action="wait")] * 4, Policy(end_of_turn_threshold=0.8))
    events = run(engine, [True] * 10, 60)
    reads = of(events, "pause_read")
    assert [e["scheduled_ms"] for e in reads] == [200, 500, 800, 1200]
    # Speech ended at 320 ms; packets are 32 ms long, so each read lands on the first packet at or past its time.
    assert [e["silence_ms"] for e in reads] == [224.0, 512.0, 800.0, 1216.0]
    assert [c["silence_ms"] for c in engine.calls] == [224.0, 512.0, 800.0, 1216.0]
    assert of(events, "speech_end")[0]["ended_ms"] == 320.0
    assert not of(events, "reply")


def test_the_reply_fires_at_the_last_reads_deadline_and_no_later_read_runs():
    engine = FakeEngine([Cue(end_of_turn=0.6, action="wait", reply_after_ms=320.0)])
    events = run(engine, [True] * 10, 60)
    reply, = of(events, "reply")
    assert (reply["waited_ms"], reply["reason"], reply["deadline_ms"], reply["turn"]) == (
        320.0, "reply deadline reached", 320.0, 1)
    assert len(engine.calls) == 1


def test_speech_before_the_deadline_cancels_the_pending_reply():
    engine = FakeEngine([Cue(end_of_turn=0.4, action="wait", reply_after_ms=700.0)])
    events = run(engine, [True] * 10 + [False] * 10 + [True] * 10, 30)
    resumed, = of(events, "resumed")
    assert resumed["silence_ms"] == 384.0
    assert not of(events, "reply")
    kinds = [e["type"] for e in events]
    assert kinds[kinds.index("resumed") + 1] == "speech_start"


def test_a_sure_score_replies_at_the_read_and_a_long_silence_is_named_as_the_timeout():
    sure = run(FakeEngine([Cue(end_of_turn=0.95, action="end_turn", reply_after_ms=0.0)]), [True] * 10, 30)
    assert of(sure, "reply")[0]["reason"] == "score and silence"
    late = FakeEngine([Cue(end_of_turn=0.1, action="wait", reply_after_ms=1500.0)] * 4)
    reply, = of(run(late, [True] * 10, 80), "reply")
    assert reply["reason"] == "hard timeout" and reply["waited_ms"] >= 1500


def test_an_overlap_read_becomes_an_interrupt_and_playback_never_opens_a_pause():
    engine = FakeEngine()
    events = run(engine, [True] * 12, 40, agent=True,
                 overlap={20: overlap_read("interrupt", barge_in=0.9, backchannel=0.1, echo=0.05)})
    assert events[0]["type"] == "agent_start"
    assert of(events, "overlap_read")[0]["reason"] == "caller takes the floor"
    interrupt, = of(events, "interrupt")
    assert interrupt["after_ms"] == 512.0 and interrupt["onset_ms"] == 128.0
    assert of(events, "speech_end")[0]["during_playback"] and not engine.calls


@pytest.mark.parametrize("cue, reason", [
    (dict(barge_in=0.9, echo=0.8), "the agent's own voice (echo)"),
    (dict(barge_in=0.1, backchannel=0.8, echo=0.1), "an acknowledgement"),
    (dict(barge_in=0.2, echo=0.1), "below the interruption threshold")])
def test_an_ignored_overlap_read_names_echo_an_acknowledgement_or_a_low_score(cue, reason):
    read = dict(action="ignore", cue=cue, onset_ms=0.0, read_ms=500, audio_end_ms=500.0)
    events = run(FakeEngine(), [True] * 5, 20, agent=True, overlap={16: read})
    assert of(events, "overlap_read")[0]["reason"] == reason
    assert not of(events, "interrupt")


def test_after_an_interruption_the_agent_stopping_opens_a_pause_from_the_end_of_the_callers_speech():
    engine = FakeEngine([Cue(end_of_turn=0.95, action="end_turn", reply_after_ms=0.0)])
    playing = [True] * 24 + [False] * 40
    events = run(engine, [True] * 12, 64, agent=playing,
                 overlap={20: overlap_read("interrupt", barge_in=0.9)})
    assert [e["type"] for e in events if e["type"] in ("interrupt", "agent_end", "reply")] == [
        "interrupt", "agent_end", "reply"]
    assert of(events, "pause_read")[0]["silence_ms"] >= 200


def test_an_acknowledgement_over_the_agent_never_becomes_a_turn():
    events = run(FakeEngine(), [False] * 4 + [True] * 6, 60, agent=[True] * 30 + [False] * 30,
                 overlap={12: overlap_read("ignore", barge_in=0.1, backchannel=0.9)})
    assert of(events, "speech_end")[0]["during_playback"]
    assert not of(events, "caller_turn") and not of(events, "pause_read") and not of(events, "reply")


def test_speech_still_going_when_the_agent_stops_becomes_the_callers_turn():
    engine = FakeEngine([Cue(end_of_turn=0.95, action="end_turn", reply_after_ms=0.0)])
    events = run(engine, [False] * 4 + [True] * 20, 60, agent=[True] * 12 + [False] * 48)
    turn, = of(events, "caller_turn")
    assert turn["t"] == 13 * 32.0 and turn["onset_ms"] == 6 * 32.0
    speech_end, = of(events, "speech_end")
    assert not speech_end["during_playback"]
    assert of(events, "reply")[0]["turn"] == 1


def test_a_packet_of_the_wrong_size_is_refused():
    host = Host(FakeEngine(), FakeDetector([]))
    with pytest.raises(ValueError):
        host.push(bytes(100), QUIET, False)


def test_the_loudness_gate_starts_on_sound_and_ends_after_quiet():
    tone = (8000 * np.sin(np.arange(512) * 0.3)).astype("<i2").tobytes()
    gate = host_module.EnergyGate()
    seen = [gate.push(tone)["event"] for _ in range(4)] + [gate.push(QUIET)["event"] for _ in range(8)]
    assert seen.index("speech_start") == 1 and seen.index("speech_end") == 4 + 5
    assert gate.push(QUIET)["silence_ms"] == 9 * 32


def test_a_file_without_a_voice_detector_gets_the_basic_detector():
    engine = FakeEngine()
    engine.live = lambda **options: (_ for _ in ()).throw(ValueError("live playback requires a Full model with VAD"))
    detector, running = host_module.make_detector(engine, "adaptive")
    assert isinstance(detector, host_module.BasicDetector) and "loudness gate" in running and "Full model" in running
    with pytest.raises(ValueError):
        host_module.make_detector(engine, "nonsense")


def test_hard_timeout_precedes_first_read():
    engine = FakeEngine(policy=Policy(reply_timeout_ms=150))
    reply, = of(run(engine, [True]*10, 50, pause_reads=(900,)), "reply")
    assert reply["reason"] == "hard timeout" and reply["waited_ms"] == 160
    assert not engine.calls


def test_read_in_middle_of_packet_cannot_see_later_audio():
    engine = FakeEngine([Cue(action="ignore")])
    detector = host_module.BasicDetector(engine, (500,))
    detector.pending = [(8000, 0, 500)]
    detector.active = True
    engine.predict = Mock(return_value=Cue(action="ignore"))
    for _ in range(16):
        detector.push(QUIET, QUIET, True)
    assert len(engine.predict.call_args.args[0]) == 16000
    assert len(engine.predict.call_args.kwargs["agent_audio"]) == 16000
