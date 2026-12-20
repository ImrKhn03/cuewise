"""CuewiseTurnProcessor on a scripted model: the turn, interruption, speech-to-text and pace frames Pipecat receives."""
import asyncio
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pipecat")
from pipecat.frames.frames import (BotStartedSpeakingFrame, InputAudioRawFrame, InterimTranscriptionFrame,  # noqa: E402
                                   ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame,
                                   TranscriptionFinalizedFrame, TranscriptionFrame, TTSUpdateSettingsFrame,
                                   VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)
from pipecat.tests.utils import run_test  # noqa: E402

from cuewise import Cue, Policy  # noqa: E402
from cuewise.host import PACKET  # noqa: E402
from cuewise.integrations.pipecat import CuewiseAudioFrame, CuewiseEventsFrame, CuewiseTurnProcessor  # noqa: E402

SILENT = bytes(PACKET)
TURN_FRAMES = (VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame, ProposedUserStartedSpeakingFrame,
               ProposedUserStoppedSpeakingFrame)


class ScriptedStream:
    """The model's live stream, scripted: voiced packets start speech after two and end it after three quiet ones;
    `reads` maps a packet number (from 1) to an overlap read's result."""

    def __init__(self, voiced, reads):
        self.voiced, self.reads = voiced, reads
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
                   speaking=self.speaking, event=event, at_ms=self.i * 32.0, silence_ms=self.off / 16)
        if self.i in self.reads:
            action, cue = self.reads[self.i]
            out.update(action=action, cue=dict(cue, action=action), onset_ms=(self.i - 16) * 32.0, read_ms=500)
        return [out]


class ScriptedModel:
    heads = ("end_of_turn", "barge_in", "backchannel", "echo")
    skills = ("voice_activity", "speaking_rate")

    def __init__(self, voiced, reads=None, cues=()):
        self.policy = Policy(end_of_turn_threshold=0.8, silence_slope=3.0, reply_timeout_ms=1500)
        self.stream = ScriptedStream(voiced, reads or {})
        self.cues = list(cues)

    def live(self, reads, detector):
        return self.stream

    def predict(self, audio, **options):
        return self.cues.pop(0)


def numbered(n):
    """Packets whose samples all equal their number from 1, so the audio speech-to-text receives is traceable."""
    return [np.full(512, i + 1, "<i2").tobytes() for i in range(n)]


def heard(frames):
    """Which numbered packets reached speech-to-text, in order (0 for silence)."""
    return [int(np.frombuffer(f.audio, "<i2")[0]) for f in frames if type(f) is InputAudioRawFrame]


def call(model, playing, frames=None, **options):
    packets = numbered(len(playing))
    frames = frames or [CuewiseAudioFrame(audio=p, sample_rate=16000, num_channels=1, reference=SILENT, playing=(on,))
                        for p, on in zip(packets, playing)]
    turns = CuewiseTurnProcessor(model, room_filter=False, **options)
    down, _ = asyncio.run(run_test(turns, frames_to_send=frames))
    return down


def turn_frames(down):
    return [type(f) for f in down if isinstance(f, TURN_FRAMES)]


def events(down):
    return [e for f in down if isinstance(f, CuewiseEventsFrame) for e in f.events]


def test_a_finished_turn_opens_and_closes_through_pipecats_external_turn_frames():
    model = ScriptedModel([True] * 10, cues=[Cue(end_of_turn=0.95, action="end_turn", reply_after_ms=0.0)])
    down = call(model, [False] * 30)
    assert turn_frames(down) == [VADUserStartedSpeakingFrame, ProposedUserStartedSpeakingFrame,
                                 VADUserStoppedSpeakingFrame, ProposedUserStoppedSpeakingFrame]
    assert heard(down) == list(range(1, 31))
    rows = [r for f in down if isinstance(f, CuewiseEventsFrame) for r in f.rows]
    assert len(rows) == 30 and [e["type"] for e in events(down)].count("reply") == 1


@pytest.mark.parametrize("cue", [dict(barge_in=0.1, backchannel=0.9, echo=0.1), dict(barge_in=0.8, echo=0.9)])
def test_an_acknowledgement_or_the_agents_echo_leaves_the_agent_talking_and_reaches_no_speech_to_text(cue):
    model = ScriptedModel([False] * 4 + [True] * 18, {20: ("ignore", cue)})
    down = call(model, [True] * 40)
    assert turn_frames(down) == []
    assert set(heard(down)) == {0}


def test_a_real_interruption_starts_the_callers_turn_with_what_they_said_since_just_before_they_began():
    model = ScriptedModel([False] * 4 + [True] * 30, {22: ("interrupt", dict(barge_in=0.9))})
    down = call(model, [True] * 22 + [False] * 10)
    assert turn_frames(down)[:2] == [VADUserStartedSpeakingFrame, ProposedUserStartedSpeakingFrame]
    words = [n for n in heard(down) if n]
    # The read names its onset 16 packets back (packet 6, 192 ms): 300 ms of pre-roll reaches back to packet 0.
    assert words == list(range(1, 33))
    assert heard(down)[:21] == [0] * 21


def test_with_interruptions_off_the_model_still_reads_but_the_agent_is_never_stopped():
    model = ScriptedModel([False] * 4 + [True] * 18, {22: ("interrupt", dict(barge_in=0.9))})
    down = call(model, [True] * 40, interruptions=False)
    assert turn_frames(down) == []
    assert [e["type"] for e in events(down)].count("interrupt") == 1


def test_speech_still_going_when_the_agent_stops_becomes_the_callers_turn():
    model = ScriptedModel([False] * 4 + [True] * 20, cues=[Cue(end_of_turn=0.95, action="end_turn",
                                                              reply_after_ms=0.0)])
    down = call(model, [True] * 12 + [False] * 30)
    assert turn_frames(down) == [VADUserStartedSpeakingFrame, ProposedUserStartedSpeakingFrame,
                                 VADUserStoppedSpeakingFrame, ProposedUserStoppedSpeakingFrame]
    assert [n for n in heard(down) if n][:3] == [1, 2, 3]


def test_the_callers_pace_becomes_a_voice_speed_update():
    model = ScriptedModel([True] * 10, cues=[Cue(end_of_turn=0.95, action="end_turn", reply_after_ms=0.0,
                                                 speaking_rate=4.65)])
    asked = []

    def pace(speed):
        asked.append(speed)
        return TTSUpdateSettingsFrame(settings={"speed": speed})

    down = call(model, [False] * 30, pace=pace)
    assert asked == [1.13]
    assert sum(isinstance(f, TTSUpdateSettingsFrame) for f in down) == 1


def test_plain_audio_frames_of_any_size_are_cut_into_packets_and_the_bots_speech_counts_as_playback():
    model = ScriptedModel([False] * 30)
    audio = b"".join(numbered(10))
    frames = [BotStartedSpeakingFrame()] + [InputAudioRawFrame(audio=audio[i:i + 640], sample_rate=16000,
                                                               num_channels=1) for i in range(0, len(audio), 640)]
    down = call(model, [], frames=frames)
    rows = [r for f in down if isinstance(f, CuewiseEventsFrame) for r in f.rows]
    assert len(rows) == 10 and all(r[4] for r in rows)
    assert events(down)[0]["type"] == "agent_start"


ROOM_FILTER = Path(__file__).resolve().parents[1] / "runs" / "full-v098" / "room-filter" / "cuewise-full.onnx"


@pytest.mark.skipif(not ROOM_FILTER.exists(), reason="the v0.9.8 room-filter file is not on this computer")
def test_with_the_room_filter_speech_to_text_hears_cleaned_audio_while_the_model_reads_the_raw_microphone():
    from cuewise import Cuewise
    from cuewise.host import Host, make_detector
    from cuewise.suppression import NoiseSuppression

    mic = np.random.default_rng(10).integers(-250, 250, 8 * 512).astype("<i2").tobytes()
    ref = bytes(len(mic))
    frames = [CuewiseAudioFrame(audio=mic, sample_rate=16000, num_channels=1, reference=ref, playing=(False,) * 8)]
    engine = Cuewise.load(ROOM_FILTER, threads=2)
    turns = CuewiseTurnProcessor(engine, room_filter=True)
    assert turns.room_filter
    down, _ = asyncio.run(run_test(turns, frames_to_send=frames))
    to_text = b"".join(f.audio for f in down if type(f) is InputAudioRawFrame)
    cleaner = NoiseSuppression(engine)
    assert to_text == b"".join(cleaner.push(mic[i:i + PACKET], ref[i:i + PACKET])[0] for i in range(0, len(mic), PACKET))
    assert to_text != mic
    raw_host = Host(engine, make_detector(engine, "adaptive", (500, 800))[0])
    expected = [row for i in range(0, len(mic), PACKET) for row in raw_host.push(mic[i:i + PACKET], SILENT, False)[0]]
    rows = [row for f in down if isinstance(f, CuewiseEventsFrame) for row in f.rows]
    assert rows == expected


def finalized(frames):
    """What reaches the user aggregator, with the frames sent apart in time, as in a call."""
    from pipecat.tests.utils import SleepFrame
    from cuewise.integrations.pipecat import CuewiseTranscriptFinalizer
    spaced = [item for frame in frames for item in (frame, SleepFrame(sleep=0.02))]
    down, _ = asyncio.run(run_test(CuewiseTranscriptFinalizer(), frames_to_send=spaced, expected_down_frames=None))
    return [f for f in down if isinstance(f, (TranscriptionFrame, TranscriptionFinalizedFrame))]


def said(text, final=True):
    return (TranscriptionFrame if final else InterimTranscriptionFrame)(text, "caller", "")


def test_at_cuewises_reply_the_words_heard_so_far_become_the_final_transcript_without_waiting():
    out = finalized([VADUserStoppedSpeakingFrame(), said("book a table", final=False), ProposedUserStoppedSpeakingFrame(),
                     said("Book a table for two.")])
    assert [(type(f), f.text, f.finalized) for f in out] == [(TranscriptionFrame, "book a table", True)]


def test_a_final_already_in_is_kept_and_a_partial_after_it_only_confirms_the_turn():
    out = finalized([VADUserStoppedSpeakingFrame(), said("Book a table."), said("hmm", final=False),
                     ProposedUserStoppedSpeakingFrame()])
    assert [(type(f), getattr(f, "text", None)) for f in out] == [(TranscriptionFrame, "Book a table."),
                                                                  (TranscriptionFinalizedFrame, None)]


def test_the_next_turns_own_words_are_never_dropped():
    out = finalized([VADUserStoppedSpeakingFrame(), said("book a table", final=False), ProposedUserStoppedSpeakingFrame(),
                     VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame(), said("for tonight please")])
    assert [f.text for f in out] == ["book a table", "for tonight please"]


def test_nothing_heard_adds_nothing():
    assert finalized([VADUserStoppedSpeakingFrame(), ProposedUserStoppedSpeakingFrame()]) == []
