"""The microphone test console: its host loop on a scripted detector, its settings checks and its model list."""
import io
import re
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mic_console"))

import console_session as cs  # noqa: E402
import server as console  # noqa: E402
from cuewise import Cue, Policy  # noqa: E402

QUIET = bytes(cs.PACKET)
LATEST = ROOT / "runs" / "full-v097" / "candidate" / "cuewise-full.onnx"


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


def run(engine, voiced, packets, agent=False, overlap=None, **options):
    session = cs.ConsoleSession(engine, FakeDetector(voiced, overlap), **options)
    events = []
    for _ in range(packets):
        events += session.push(QUIET, QUIET, agent)[1]
    return events


def of(events, kind):
    return [e for e in events if e["type"] == kind]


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
    assert (reply["waited_ms"], reply["reason"], reply["deadline_ms"]) == (320.0, "reply deadline reached", 320.0)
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
    read = dict(action="interrupt", cue=dict(barge_in=0.9, backchannel=0.1, echo=0.05, action="interrupt"),
                onset_ms=128.0, read_ms=500, audio_end_ms=628.0)
    engine = FakeEngine()
    events = run(engine, [True] * 12, 40, agent=True, overlap={20: read})
    assert events[0]["type"] == "agent_start"
    assert of(events, "overlap_read")[0]["reason"] == "caller takes the floor"
    assert of(events, "interrupt")[0]["after_ms"] == 512.0
    assert of(events, "speech_end")[0]["during_playback"] and not engine.calls


def test_an_ignored_overlap_read_says_whether_echo_or_a_low_score_was_the_reason():
    def reason(cue):
        read = dict(action="ignore", cue=cue, onset_ms=0.0, read_ms=500, audio_end_ms=500.0)
        return of(run(FakeEngine(), [True] * 5, 20, agent=True, overlap={16: read}), "overlap_read")[0]["reason"]

    assert reason(dict(barge_in=0.9, echo=0.8)) == "the agent's own voice (echo)"
    assert reason(dict(barge_in=0.2, echo=0.1)) == "below the interruption threshold"
    assert not of(run(FakeEngine(), [True] * 5, 20, agent=True), "interrupt")


def test_a_packet_of_the_wrong_size_is_refused():
    session = cs.ConsoleSession(FakeEngine(), FakeDetector([]))
    with pytest.raises(ValueError):
        session.push(bytes(100), QUIET, False)


def test_the_loudness_gate_starts_on_sound_and_ends_after_quiet():
    tone = (8000 * np.sin(np.arange(512) * 0.3)).astype("<i2").tobytes()
    gate = cs.EnergyGate()
    seen = [gate.push(tone)["event"] for _ in range(4)] + [gate.push(QUIET)["event"] for _ in range(8)]
    assert seen.index("speech_start") == 1 and seen.index("speech_end") == 4 + 5
    assert gate.push(QUIET)["silence_ms"] == 9 * 32


def test_a_file_without_a_voice_detector_gets_the_basic_detector():
    engine = FakeEngine()
    engine.live = lambda **options: (_ for _ in ()).throw(ValueError("live playback requires a Full model with VAD"))
    detector, running = cs.make_detector(engine, "adaptive")
    assert isinstance(detector, cs.BasicDetector) and "loudness gate" in running and "Full model" in running
    with pytest.raises(ValueError):
        cs.make_detector(engine, "nonsense")


def test_models_are_listed_newest_first_and_only_finished_builds(tmp_path):
    for name in ("runs/full-v097/candidate/cuewise-full.onnx", "runs/full-v096/candidate/cuewise-full.onnx",
                 "runs/full-v09/voice/cuewise-full.onnx", "runs/full-v097/stage-language/cuewise-full.onnx",
                 "runs/full-v0910/candidate/cuewise-full.onnx", "runs/release-v0.8/cuewise-v0.8-fast.int8.onnx",
                 "cache/smart-turn-v3.2.onnx"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    found = console.discover(tmp_path, tmp_path / "cache")
    assert [m.label for m in found] == ["Full v0.9.10 (candidate)", "Full v0.9.7 (candidate)",
                                        "Full v0.9.6 (candidate)", "Full v0.9 (voice)", "Fast v0.8 (int8)",
                                        "Smart Turn v3.2 (baseline, end of turn only)"]
    assert found[0].id == "runs/full-v0910/candidate/cuewise-full.onnx"
    assert console.version_of("full-v097") == (0, 9, 7) and console.version_of("notes") is None


def test_settings_from_the_page_are_checked(tmp_path):
    model = console.ModelFile("runs/a.onnx", "A", tmp_path / "a.onnx", (0, 9, 7), 0)
    models = {model.id: model}
    plain = console.parse(dict(model="runs/a.onnx"), models)
    assert plain["policy"] == {} and plain["pause_reads"] == (200, 500, 800, 1200) and plain["threads"] == 4
    assert plain["overlap_reads"] == (500, 800) and plain["languages"] is None and plain["raw_echo"] is False
    full = console.parse(dict(model="runs/a.onnx", threads=2, languages=["en", "hi"],
                              policy=dict(end_of_turn_threshold=0.7, max_hold_ms=900, silence_slope=None),
                              host=dict(pause_reads=[300, 900], overlap_reads=[800], detector="legacy")), models)
    assert full["policy"] == dict(end_of_turn_threshold=0.7, max_hold_ms=900) and full["languages"] == ("en", "hi")
    assert Policy(**full["policy"]).max_hold_ms == 900
    for bad in (dict(model="../../etc/passwd"), dict(model=str(tmp_path / "a.onnx")), dict(model=None),
                dict(model="runs/a.onnx", threads=0), dict(model="runs/a.onnx", threads=True),
                dict(model="runs/a.onnx", policy=dict(end_of_turn_threshold=1.5)),
                dict(model="runs/a.onnx", policy=dict(max_hold_ms=10.5)),
                dict(model="runs/a.onnx", policy=dict(surprise=1)),
                dict(model="runs/a.onnx", host=dict(pause_reads=[500, 200])),
                dict(model="runs/a.onnx", host=dict(pause_reads=[])),
                dict(model="runs/a.onnx", host=dict(overlap_reads=[300])),
                dict(model="runs/a.onnx", host=dict(detector="other")),
                dict(model="runs/a.onnx", languages="en"), dict(model="runs/a.onnx", turn_profile="x"),
                dict(model="runs/a.onnx", one_read="yes"), "not an object"):
        with pytest.raises(ValueError):
            console.parse(bad, models)


def test_audio_needs_whole_records_and_a_live_call(tmp_path):
    desk = console.Console(tmp_path, tmp_path)
    with pytest.raises(ValueError):
        desk.audio("x", bytes(100))
    with pytest.raises(ValueError):
        desk.audio("x", bytes((console.MAX_RECORDS + 1) * console.RECORD))
    with pytest.raises(LookupError):
        desk.audio("x", bytes(console.RECORD))
    with pytest.raises(ValueError):
        desk.voice(dict(text=["not", "text"]))


def records(pcm: bytes) -> bytes:
    pcm += bytes(-len(pcm) % cs.PACKET)
    return b"".join(b"\0" + pcm[i:i + cs.PACKET] + QUIET for i in range(0, len(pcm), cs.PACKET))


@pytest.mark.skipif(not LATEST.exists(), reason="the v0.9.7 file is not on this computer")
def test_the_latest_file_runs_end_to_end_on_silence_and_on_a_spoken_sentence():
    desk = console.Console()
    opened = desk.open(dict(model="runs/full-v097/candidate/cuewise-full.onnx", threads=2))
    assert opened["detector"] == "live stream (adaptive)" and len(opened["model"]["languages"]) == 48
    policy = opened["config"]["policy"]
    assert policy["reply_timeout_ms"] == 1500 and 0 < policy["end_of_turn_threshold"] < 1
    quiet = desk.audio(opened["sid"], records(bytes(2 * 16000)))
    assert len(quiet["frames"]) == 32 and quiet["events"] == []   # one second, padded to whole packets
    if shutil.which("say") is None:
        pytest.skip("no built-in voice to speak a test sentence")
    with wave.open(io.BytesIO(console.synthesize("Hello, I would like to book a table for two people tonight."))) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (16000, 1, 2)
        speech = clip.readframes(clip.getnframes())
    sid = desk.open(dict(model="runs/full-v097/candidate/cuewise-full.onnx", threads=2))["sid"]
    body = records(speech + bytes(2 * 2 * 16000))
    events = []
    for start in range(0, len(body), 32 * console.RECORD):
        events += desk.audio(sid, body[start:start + 32 * console.RECORD])["events"]
    kinds = [e["type"] for e in events]
    assert "speech_start" in kinds and "speech_end" in kinds and "pause_read" in kinds
    cue = of(events, "pause_read")[-1]["cue"]
    assert {"end_of_turn", "will_continue", "language", "noise", "phone_line", "speaking_rate", "sentence_complete",
            "voice_activity", "reply_after_ms", "inference_ms"} <= set(cue)
    assert of(events, "reply")[-1]["waited_ms"] <= 1500 + 32


def test_the_page_is_served_whole_and_its_scripts_find_their_elements():
    static = ROOT / "examples" / "mic_console" / "static"
    html = (static / "index.html").read_text()
    for name, _ in console.STATIC.values():
        assert (static / name).is_file(), name
    scripts = [name for name in console.SCRIPTS if name != "capture-worklet.js"]
    source = {name: (static / name).read_text() for name in scripts}
    imported = set(re.findall(r"from '\./([a-z-]+\.js)'", "".join(source.values())))
    assert imported <= set(console.SCRIPTS) and 'src="app.js"' in html and "addModule('capture-worklet.js')" in source["app.js"]
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    for name, text in source.items():
        looked_up = set(re.findall(r"\$\('([A-Za-z0-9_]+)'\)", text))
        assert looked_up <= ids, (name, sorted(looked_up - ids))
    # API keys are typed into password fields, and nothing the page remembers between visits is a key.
    for provider in ("elevenlabs", "gemini", "openai"):
        assert f'id="key_{provider}" type="password"' in html
    # The Vertex AI key file is read in the browser and sent straight to the local console: the page keeps nothing of it.
    assert 'id="vertex_file" type="file"' in html and "$('vertex_file').value = ''" in source["settings.js"]
    # The page draws its own dropdowns, steppers, suggestion lists and tooltips instead of the browser's.
    for native in ('type="number"', ' list="', ' title="'):
        assert native not in html and all(native not in text for text in source.values()), native
    assert "enhance()" in source["app.js"] and "controls.js" in console.SCRIPTS
    remembered = re.search(r"const KEPT = \[(.*?)\];", source["settings.js"], re.S)[1]
    assert "key" not in remembered and all("localStorage" not in source[name] for name in ("app.js", "talk.js", "settings.js"))


def test_hard_timeout_precedes_first_read():
    engine = FakeEngine(policy=Policy(reply_timeout_ms=150))
    reply, = of(run(engine, [True]*10, 50, pause_reads=(900,)), "reply")
    assert reply["reason"] == "hard timeout" and reply["waited_ms"] == 160
    assert not engine.calls


def test_read_in_middle_of_packet_cannot_see_later_audio():
    engine = FakeEngine([Cue(action="ignore")])
    detector = cs.BasicDetector(engine, (500,))
    detector.pending = [(8000, 0, 500)]
    detector.active = True
    from unittest.mock import Mock
    engine.predict = Mock(return_value=Cue(action="ignore"))
    for _ in range(16):
        detector.push(QUIET, QUIET, True)
    assert len(engine.predict.call_args.args[0]) == 16000
    assert len(engine.predict.call_args.kwargs["agent_audio"]) == 16000


@pytest.mark.skipif(not LATEST.exists(), reason="Full v0.9.7 is required")
def test_preview_does_not_replace_a_call_and_observe_cannot_feed_the_agent():
    desk = console.Console()
    settings = dict(model="runs/full-v097/candidate/cuewise-full.onnx", threads=2, one_read=True)
    active = desk.open(settings)
    sid = active["sid"]
    assert active["config"]["host"]["pause_reads"] == [200]
    assert desk.open(settings, preview=True)["sid"] is None
    desk.audio(sid, records(QUIET))
    assert not desk.sessions[sid].tape
    with pytest.raises(ValueError):
        desk.for_call(sid)
    live = desk.open(dict(settings, agent=True))["sid"]
    assert not desk.close(sid)["closed"]
    old_agent = desk.for_call(live)
    assert desk.close(live)["closed"] and desk.agent is not old_agent
    with pytest.raises(LookupError):
        desk.for_call(live)
