"""The microphone test console: its settings checks, its model list, Observe mode on a real file and the start of
an Agent call's Pipecat engine. The host loop it runs is tested in test_host.py."""
import io
import re
import shutil
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mic_console"))

import server as console  # noqa: E402
from cuewise import Policy  # noqa: E402
from cuewise.host import PACKET  # noqa: E402

QUIET = bytes(PACKET)
LATEST = ROOT / "runs" / "full-v097" / "candidate" / "cuewise-full.onnx"


def of(events, kind):
    return [e for e in events if e["type"] == kind]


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
    assert plain["overlap_reads"] == (500, 800) and plain["languages"] is None
    assert "one_read" not in plain and "raw_echo" not in plain
    full = console.parse(dict(model="runs/a.onnx", threads=2, languages=["en", "hi"],
                              policy=dict(end_of_turn_threshold=0.7, barge_in_threshold=0.6, silence_slope=None),
                              host=dict(pause_reads=[300, 900], overlap_reads=[800], detector="legacy")), models)
    assert full["policy"] == dict(end_of_turn_threshold=0.7, barge_in_threshold=0.6) and full["languages"] == ("en", "hi")
    assert Policy(**full["policy"]).max_hold_ms == 0
    for bad in (dict(model="../../etc/passwd"), dict(model=str(tmp_path / "a.onnx")), dict(model=None),
                dict(model="runs/a.onnx", threads=0), dict(model="runs/a.onnx", threads=True),
                dict(model="runs/a.onnx", policy=dict(end_of_turn_threshold=1.5)),
                dict(model="runs/a.onnx", policy=dict(max_hold_ms=900)),
                dict(model="runs/a.onnx", policy=dict(hold_threshold=0.5)),
                dict(model="runs/a.onnx", policy=dict(surprise=1)),
                dict(model="runs/a.onnx", host=dict(pause_reads=[500, 200])),
                dict(model="runs/a.onnx", host=dict(pause_reads=[])),
                dict(model="runs/a.onnx", host=dict(overlap_reads=[300])),
                dict(model="runs/a.onnx", host=dict(detector="other")),
                dict(model="runs/a.onnx", languages="en"), dict(model="runs/a.onnx", turn_profile="x"),
                "not an object"):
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
    pcm += bytes(-len(pcm) % PACKET)
    return b"".join(b"\0" + pcm[i:i + PACKET] + QUIET for i in range(0, len(pcm), PACKET))


@pytest.mark.skipif(not LATEST.exists(), reason="the v0.9.7 file is not on this computer")
def test_the_latest_file_runs_end_to_end_on_silence_and_on_a_spoken_sentence():
    desk = console.Console()
    opened = desk.open(dict(model="runs/full-v097/candidate/cuewise-full.onnx", threads=2))
    assert opened["detector"] == "live stream (adaptive)" and len(opened["model"]["languages"]) == 48
    policy = opened["config"]["policy"]
    assert policy["max_hold_ms"] == 0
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


@pytest.mark.skipif(not LATEST.exists(), reason="Full v0.9.7 is required")
def test_preview_does_not_replace_a_call_and_observe_cannot_feed_the_agent():
    desk = console.Console()
    settings = dict(model="runs/full-v097/candidate/cuewise-full.onnx", threads=2)
    active = desk.open(settings)
    sid = active["sid"]
    assert active["config"]["host"]["pause_reads"] == [200, 500, 800, 1200]
    assert desk.open(settings, preview=True)["sid"] is None
    assert desk.audio(sid, records(QUIET))["frames"]
    live = desk.open(dict(settings, agent=True))["sid"]
    assert not desk.close(sid)["closed"]
    with pytest.raises(ValueError, match="Pipecat engine"):
        desk.audio(live, records(QUIET))
    assert desk.close(live)["closed"]
    with pytest.raises(LookupError):
        desk.audio(live, records(QUIET))


FAKE_ENGINE = """import json, os, sys, time
line = sys.stdin.readline()
with open(sys.argv[1], "w") as out:
    json.dump(dict(settings=json.loads(line), argv=sys.argv, env=dict(os.environ)), out)
print(json.dumps({"ready": True} if "--fail" not in sys.argv else {"error": "no model"}), flush=True)
time.sleep(60)
"""
ELEVEN, GEMINI = "sk_eleven_test_0000000", "AIza_gemini_test_000000"


def pipecat_desk(tmp_path, *extra):
    from agent import Agent, Keys
    engine = tmp_path / "engine.py"
    engine.write_text(FAKE_ENGINE)
    record = tmp_path / "seen.json"
    agent = Agent(Keys(dict(ELEVENLABS_API_KEY=ELEVEN, GEMINI_API_KEY=GEMINI)))
    return console.Console(agent=agent, pipecat=[sys.executable, str(engine), str(record), *extra]), record


def test_a_pipecat_engine_gets_its_keys_on_stdin_only_and_ends_with_the_call(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("ELEVENLABS_API_KEY", ELEVEN)
    desk, record = pipecat_desk(tmp_path)
    sid = desk.open(dict(model="runs/full-v097/candidate/cuewise-full.onnx", threads=2, agent=True))["sid"]
    answer = desk.start_pipecat(sid, dict(provider="gemini", model="gemini-test", voice="JBFqnCBsd6RMkjVDRZzb"),
                                ["http://localhost:8787"])
    assert re.fullmatch(r"ws://127\.0\.0\.1:\d+", answer["url"])
    seen = json.loads(record.read_text())
    assert seen["settings"]["keys"] == dict(elevenlabs=ELEVEN, gemini=GEMINI)
    assert seen["settings"]["model"] == str(LATEST)
    assert seen["settings"]["cuewise"] == dict(policy={}, pause_reads=[200, 500, 800, 1200], overlap_reads=[500, 800],
                                               detector="adaptive", languages=None,
                                               turn_profile="general", threads=2)
    assert seen["settings"]["agent"]["model"] == "gemini-test" and seen["settings"]["agent"]["prompt"]
    assert "--origin=http://localhost:8787" in seen["argv"] and answer["url"].rsplit(":", 1)[1] in seen["argv"]
    assert not any(key in " ".join(seen["argv"]) for key in (ELEVEN, GEMINI))
    assert not any(key in value for value in seen["env"].values() for key in (ELEVEN, GEMINI))
    process = desk.pipecat
    assert process.poll() is None
    desk.close(sid)
    assert process.poll() is not None and desk.pipecat is None


def test_a_new_call_ends_the_engine_of_the_last_one(tmp_path):
    desk, _ = pipecat_desk(tmp_path)
    settings = dict(model="runs/full-v097/candidate/cuewise-full.onnx", threads=2, agent=True)
    sid = desk.open(settings)["sid"]
    desk.start_pipecat(sid, {}, [])
    process = desk.pipecat
    desk.open(settings)
    assert process.poll() is not None and desk.pipecat is None


def test_pipecat_needs_a_live_agent_call_and_reports_a_failed_start(tmp_path):
    desk, _ = pipecat_desk(tmp_path, "--fail")
    settings = dict(model="runs/full-v097/candidate/cuewise-full.onnx", threads=2)
    observe = desk.open(settings)["sid"]
    with pytest.raises(LookupError):
        desk.start_pipecat(observe, {}, [])
    sid = desk.open(dict(settings, agent=True))["sid"]
    with pytest.raises(ValueError, match="Pipecat did not start: no model"):
        desk.start_pipecat(sid, {}, [])
    assert desk.pipecat is None
    with pytest.raises(ValueError, match="language model"):
        desk.start_pipecat(sid, dict(provider="other"), [])
