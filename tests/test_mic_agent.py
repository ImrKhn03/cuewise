"""Agent mode of the mic console, with a stand-in for the network: the keys, what each provider is sent, the
conversation the agent keeps, and which audio of a caller turn goes to speech-to-text. The keys here are made up."""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mic_console"))

import agent as ag  # noqa: E402
import console_session as cs  # noqa: E402
import providers as pv  # noqa: E402
import server as console  # noqa: E402
from cuewise import Cue  # noqa: E402
from test_mic_console import QUIET, FakeDetector, FakeEngine, of  # noqa: E402

EARS, GOOGLE, OPEN = "el-key-12345678", "g-key-12345678", "sk-test-abcdefgh"
SURE = Cue(end_of_turn=0.95, action="end_turn", reply_after_ms=0.0)


class Net:
    """Answers in order and keeps every request it was given."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, method, url, headers, body=None, timeout=30.0, on_chunk=None):
        self.calls.append(dict(method=method, url=url, headers=headers, body=body, streamed=on_chunk is not None))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, payload = answer
        payload = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        if on_chunk and 200 <= status < 300:          # a stream arrives in pieces
            for piece in (payload[:len(payload) // 2], payload[len(payload) // 2:]):
                on_chunk(piece)
        return status, payload

    def sent(self, index=-1):
        return json.loads(self.calls[index]["body"])


@pytest.fixture(autouse=True)
def plain_requests(monkeypatch):
    """These tests are about the plain requests. Streams are in test_mic_stream.py."""
    monkeypatch.setattr(pv.Client, "streaming", False)


def said(text):
    return 200, dict(status="completed", steps=[dict(type="thought", signature="s1"),
                                                 dict(type="model_output", content=[dict(type="text", text=text)])])


def desk(net, **keys):
    return ag.Agent(ag.Keys({name.upper() + "_API_KEY": value for name, value in keys.items()}), net)


def test_keys_come_from_the_environment_or_the_page_and_are_never_shown():
    keys = ag.Keys({"ELEVENLABS_API_KEY": EARS, "GOOGLE_API_KEY": f" {GOOGLE} ", "OPENAI_API_KEY": "short"})
    assert keys.status() == dict(elevenlabs=True, gemini=True, openai=False, vertex=False)
    assert "12345678" not in repr(keys)
    assert keys.update({"openai": f" {OPEN} ", "gemini": None}) == dict(elevenlabs=True, gemini=False, openai=True,
                                                                         vertex=False)
    assert keys.get("openai") == OPEN and keys.get("elevenlabs") == EARS
    with pytest.raises(ag.MissingKey, match="Gemini API key"):
        keys.get("gemini")
    for bad in ({"openai": "short"}, {"openai": "a key with spaces in it"}, {"openai": "line\r\nbreak-12345"},
                {"other": "x" * 20}, {"openai": 5}, {}, None):
        with pytest.raises(ValueError):
            keys.update(bad)
    assert keys.get("openai") == OPEN


def test_speech_to_text_sends_raw_pcm_in_a_form_and_returns_the_words():
    net, pcm = Net((200, dict(text=" Hello   there ", language_code="eng"))), bytes(range(200)) * 40
    heard = pv.ElevenLabs(EARS, net).transcribe(pcm, "scribe_v3", "en")
    call, = net.calls
    assert heard == dict(text="Hello there", language="eng", words=[], entities=[])
    assert (call["method"], call["url"]) == ("POST", "https://api.elevenlabs.io/v1/speech-to-text")
    assert call["headers"]["xi-api-key"] == EARS
    boundary = call["headers"]["Content-Type"].split("boundary=")[1].encode()
    parts = call["body"].split(b"--" + boundary)
    assert parts[0] == b"" and parts[-1] == b"--\r\n" and len(parts) == 7
    for name, value in (("model_id", "scribe_v3"), ("file_format", "pcm_s16le_16"), ("tag_audio_events", "false"),
                        ("language_code", "en")):
        assert f'name="{name}"\r\n\r\n{value}\r\n'.encode() in call["body"]
    assert parts[-2].endswith(b"\r\n\r\n" + pcm + b"\r\n") and b'filename="turn.pcm"' in parts[-2]
    with pytest.raises(pv.ProviderError, match="without text"):
        pv.ElevenLabs(EARS, Net((200, dict(words=[])))).transcribe(pcm, "scribe_v3")


def test_text_to_speech_asks_for_the_rate_the_page_plays():
    net = Net((200, b"\x01\x00" * 400 + b"\x07"), (200, b""))
    audio = pv.ElevenLabs(EARS, net).speak("Hello.", "JBFqnCBsd6RMkjVDRZzb", "eleven_flash_v2_5")
    call, = net.calls
    assert call["url"] == "https://api.elevenlabs.io/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb?output_format=pcm_16000"
    assert net.sent() == dict(text="Hello.", model_id="eleven_flash_v2_5")
    assert audio == b"\x01\x00" * 400                      # whole samples only
    with pytest.raises(pv.ProviderError, match="no audio"):
        pv.ElevenLabs(EARS, net).speak("Hello.", "JBFqnCBsd6RMkjVDRZzb", "eleven_flash_v2_5")


def test_gemini_is_sent_the_conversation_with_its_own_steps_unchanged(monkeypatch):
    monkeypatch.setattr(pv.Gemini, "levels", {})
    net = Net(said("It is  sunny."))
    earlier = [dict(user="Hi", agent="Hello!", raw=[dict(type="thought", signature="s0"),
                                                    dict(type="model_output", content=[])], by="gemini"),
               dict(user="And?", agent="Yes.", raw=None, by="openai"), dict(user="Weather?", agent=None)]
    text, raw = pv.Gemini(GOOGLE, net).reply("gemini-4-hydrogen", "Be brief.", earlier)
    call, sent = net.calls[0], net.sent()
    assert (text, [step["type"] for step in raw]) == ("It is sunny.", ["thought", "model_output"])
    assert call["url"] == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert call["headers"]["x-goog-api-key"] == GOOGLE and call["headers"]["Api-Revision"] == "2026-05-20"
    assert (sent["model"], sent["system_instruction"], sent["store"]) == ("gemini-4-hydrogen", "Be brief.", False)
    assert sent["generation_config"] == dict(thinking_level="low")      # Gemini 4 refuses "minimal"
    user = lambda words: dict(type="user_input", content=[dict(type="text", text=words)])  # noqa: E731
    assert sent["input"] == [user("Hi"), *earlier[0]["raw"], user("And?"),
                             dict(type="model_output", content=[dict(type="text", text="Yes.")]), user("Weather?")]
    with pytest.raises(pv.ProviderError, match="no text .status: failed"):
        pv.Gemini(GOOGLE, Net((200, dict(status="failed", steps=[])))).reply("gemini-4-hydrogen", "x", earlier)


def test_a_model_is_asked_for_the_least_thinking_it_accepts_and_that_is_remembered(monkeypatch):
    monkeypatch.setattr(pv.Gemini, "levels", {})
    refusal = (400, dict(error=dict(message="thinking_level is not supported by this model")))
    level = lambda net, index: net.sent(index).get("generation_config", {}).get("thinking_level")  # noqa: E731
    net = Net(refusal, said("Fine."), said("Again."))
    writer, turns = pv.Gemini(GOOGLE, net), [dict(user="Hi", agent=None)]
    assert writer.reply("gemini-x", "s", turns)[0] == "Fine."
    assert [level(net, 0), level(net, 1)] == ["minimal", "low"]
    assert writer.reply("gemini-x", "s", turns)[0] == "Again." and level(net, 2) == "low"
    none = Net(refusal, refusal, said("Plain."), said("Still plain."))
    assert pv.Gemini(GOOGLE, none).reply("gemini-z", "s", turns)[0] == "Plain."
    assert pv.Gemini(GOOGLE, none).reply("gemini-z", "s", turns)[0] == "Still plain."
    assert [level(none, index) for index in range(4)] == ["minimal", "low", None, None]
    four = Net(refusal, said("Four."))
    assert pv.Gemini(GOOGLE, four).reply("gemini-4-neon", "s", turns)[0] == "Four."
    assert [level(four, 0), level(four, 1)] == ["low", None]
    other = Net((400, dict(error=dict(message="the model name is unknown"))))
    with pytest.raises(pv.ProviderError, match="HTTP 400: the model name is unknown"):
        pv.Gemini(GOOGLE, other).reply("gemini-y", "s", turns)
    assert len(other.calls) == 1


def test_openai_is_sent_messages_and_its_output_text_is_read(monkeypatch):
    monkeypatch.setattr(pv.OpenAI, "plain", set())
    answer = dict(status="completed", output=[dict(type="reasoning", summary=[]), dict(
        type="message", role="assistant", content=[dict(type="output_text", text="Sure,\nwhich one?")])])
    net = Net((200, answer))
    turns = [dict(user="Hi", agent="Hello!", raw=[1], by="gemini"), dict(user="Book a table", agent=None)]
    text, raw = pv.OpenAI(OPEN, net).reply("gpt-6-luna", "Be brief.", turns)
    assert (text, raw) == ("Sure, which one?", None)
    assert net.calls[0]["url"] == "https://api.openai.com/v1/responses"
    assert net.calls[0]["headers"]["Authorization"] == f"Bearer {OPEN}"
    assert net.sent() == dict(model="gpt-6-luna", instructions="Be brief.", store=False, reasoning=dict(effort="low"),
                              input=[dict(role="user", content="Hi"), dict(role="assistant", content="Hello!"),
                                     dict(role="user", content="Book a table")])


def test_an_error_never_shows_a_key():
    leak = dict(error=dict(message=f"Incorrect API key provided: {OPEN}. Also sk-proj-****wxyz and AIzaSyD-abc_123456"))
    for client in (pv.OpenAI(OPEN, Net((401, leak))), pv.Gemini(GOOGLE, Net((401, leak)))):
        with pytest.raises(pv.ProviderError) as caught:
            client.reply("m", "s", [dict(user="Hi", agent=None)])
        text = str(caught.value)
        assert caught.value.status == 401 and "HTTP 401" in text and "[key]" in text
        assert OPEN not in text and "wxyz" not in text and "AIza" not in text
    down = pv.ElevenLabs(EARS, Net(OSError(f"connection refused while sending {EARS}")))
    with pytest.raises(pv.ProviderError, match="could not be reached") as caught:
        down.voices()
    assert caught.value.status == 0 and EARS not in str(caught.value)
    assert pv.reason(b'{"detail":{"status":"quota_exceeded","message":"No credits left"}}', EARS) == "No credits left"
    assert pv.reason(b'{"detail":[{"msg":"field required","loc":["body"]}]}', EARS) == "field required"
    assert pv.reason(b"<html>Bad gateway</html>", EARS) == "<html>Bad gateway</html>"


def test_the_lists_keep_voices_speaking_models_and_plain_text_models():
    net = Net((200, dict(voices=[dict(voice_id="abc123XYZ", name="Asha"), dict(name="no id")])),
              (200, [dict(model_id="eleven_flash_v2_5", name="Flash", can_do_text_to_speech=True),
                     dict(model_id="scribe_v3", can_do_text_to_speech=False)]),
              (200, dict(models=[dict(name="models/gemini-4-neon"), dict(name="models/gemini-3.8-flash-tts"),
                                 dict(name="models/gemini-4-hydrogen"), dict(name="models/veo-4")])),
              (200, dict(data=[dict(id="gpt-6-luna"), dict(id="gpt-realtime-2"), dict(id="whisper-1"),
                               dict(id="gpt-6.3-astra")])))
    found = desk(net, elevenlabs=EARS, gemini=GOOGLE, openai=OPEN).options()
    assert found == dict(voices=[dict(id="abc123XYZ", name="Asha")], tts_models=[dict(id="eleven_flash_v2_5", name="Flash")],
                         models=dict(gemini=["gemini-4-hydrogen", "gemini-4-neon"], openai=["gpt-6-luna", "gpt-6.3-astra"],
                                     vertex=[]),
                         problems={})
    assert [call["url"].split(".", 1)[1] for call in net.calls] == [
        "elevenlabs.io/v2/voices?page_size=100", "elevenlabs.io/v1/models",
        "googleapis.com/v1beta/models?pageSize=200", "openai.com/v1/models"]
    partly = desk(Net((403, dict(detail="no access")), (200, [])), elevenlabs=EARS).options()
    assert partly["problems"] == dict(voices="ElevenLabs answered HTTP 403: no access") and partly["models"]["gemini"] == []


def test_a_reply_is_remembered_and_an_interruption_is_told_to_the_model():
    net = Net((200, b"\x01\x00" * 400), said("Hello! What do you need?"), said("Two pizzas, got it."))
    agent = desk(net, elevenlabs=EARS, gemini=GOOGLE)
    assert agent.speak(dict(text="Hi there!", opening=True)) == b"\x01\x00" * 400
    first = agent.think(dict(turn=1, text="I want pizza", provider="gemini", prompt="Be brief."))
    assert first["text"] == "Hello! What do you need?" and first["ms"] >= 0
    agent.think(dict(turn=2, text="Two please", interrupted="Hello! What"))
    sent = net.sent()
    assert sent["system_instruction"] == ag.PROMPT + '\nYou opened the call by saying: "Hi there!"'
    assert [step["type"] for step in sent["input"]] == ["user_input", "thought", "model_output", "user_input"]
    assert sent["input"][-1]["content"][0]["text"] == (
        '[The caller interrupted your last reply. They heard only: "Hello! What"]\nTwo please')
    assert [exchange["agent"] for exchange in agent.turns] == ["Hello! What do you need?", "Two pizzas, got it."]
    agent.reset()
    assert agent.turns == [] and agent.opening is None


def test_a_cancelled_reply_is_forgotten_whether_it_arrived_or_not():
    agent = desk(Net(said("One."), said("Two."), said("Three.")), gemini=GOOGLE)
    agent.think(dict(turn=1, text="first"))
    agent.undo(dict(turn=1))                 # it had arrived: taken out
    agent.undo(dict(turn=2))                 # still on its way: dropped when it lands
    assert agent.think(dict(turn=2, text="second"))["text"] == "Two."
    agent.think(dict(turn=3, text="first and second"))
    assert [exchange["user"] for exchange in agent.turns] == ["first and second"] and agent.cancelled == set()


def test_the_model_is_shown_only_the_latest_exchanges():
    net = Net(*[said(f"Reply {i}.") for i in range(ag.MEMORY + 3)])
    agent = desk(net, openai=OPEN, gemini=GOOGLE)
    for i in range(ag.MEMORY + 3):
        agent.think(dict(turn=i + 1, text=f"Question {i}"))
    assert len(agent.turns) == ag.MEMORY
    assert sum(step["type"] == "user_input" for step in net.sent()["input"]) == ag.MEMORY + 1


def test_hearing_needs_a_key_and_skips_a_blip():
    with pytest.raises(ag.MissingKey, match="ElevenLabs API key"):
        desk(Net()).hear(bytes(64000), {})
    net = Net((200, dict(text="Hello", language_code="eng")))
    agent = desk(net, elevenlabs=EARS)
    assert agent.hear(bytes(3200), {}) == dict(text="", ms=0, seconds=0.1) and not net.calls
    heard = agent.hear(bytes(64000), dict(stt_model="scribe_v3", language="hi"))
    assert (heard["text"], heard["language"], heard["seconds"]) == ("Hello", "eng", 2.0)
    assert b'name="language_code"\r\n\r\nhi\r\n' in net.calls[0]["body"]


def test_what_the_page_sends_is_checked_before_any_request():
    net = Net()
    agent = desk(net, elevenlabs=EARS, gemini=GOOGLE, openai=OPEN)
    for payload in (None, dict(turn=1), dict(turn=1, text=""), dict(turn=0, text="x"), dict(turn=True, text="x"),
                    dict(turn=1, text="x", provider="other"), dict(turn=1, text="x", model="bad model"),
                    dict(turn=1, text="x", model="m\r\nX-Evil: 1"), dict(turn=1, text="x" * 4001),
                    dict(turn=1, text="x", prompt="")):
        with pytest.raises(ValueError):
            agent.think(payload)
    for payload in (None, dict(text=""), dict(text="Hi", voice="../../v1/models"), dict(text="Hi", voice="ab"),
                    dict(text="Hi", tts_model="a b"), dict(text="x" * 2001)):
        with pytest.raises(ValueError):
            agent.speak(payload)
    for payload in (dict(stt_model="a/b"), dict(language="english language"), dict(language="e\nn")):
        with pytest.raises(ValueError):
            agent.hear(bytes(64000), payload)
    with pytest.raises(ValueError):
        agent.undo(dict(turn="1"))
    assert not net.calls


def call(engine, voiced, packets, agent=lambda i: False, overlap=None):
    """A test call whose packet number i is filled with the value i, so audio shows which packets it holds."""
    session, events = cs.ConsoleSession(engine, FakeDetector(voiced, overlap)), []
    for i in range(1, packets + 1):
        events += session.push(np.full(cs.FRAME, i, dtype="<i2").tobytes(), QUIET, agent(i))[1]
    return session, events


def packets(pcm):
    return sorted(set(np.frombuffer(pcm, dtype="<i2").tolist()))


def test_a_reply_names_its_turn_and_the_audio_starts_before_the_detected_speech():
    session, events = call(FakeEngine([SURE]), [False] * 30 + [True] * 10, 60)
    reply, = of(events, "reply")
    assert reply["turn"] == 1
    # Speech is reported at packet 32. Keep 600 ms before it and 128 ms after speech ends.
    assert packets(session.turn_audio(1, 1)) == list(range(14, 45))
    assert len(session.turn_audio(1, 1)) == 2 * (44 * 512 - (32 * 512 - cs.PREROLL))
    for first, last in ((1, 2), (0, 1), (2, 1)):
        with pytest.raises(LookupError):
            session.turn_audio(first, last)


def test_speech_over_the_agent_that_was_ignored_is_not_part_of_the_next_turn():
    voiced = [False] * 10 + [True] * 5 + [False] * 31 + [True] * 10
    session, events = call(FakeEngine([SURE]), voiced, 80, agent=lambda i: i <= 40)
    assert [e["during_playback"] for e in of(events, "speech_start")] == [True, False]
    assert of(events, "reply")[0]["turn"] == 1
    # Pre-roll cannot reach back into the previous agent's playback.
    assert packets(session.turn_audio(1, 1))[0] == 41


def test_an_interruption_starts_the_turn_and_a_talked_through_reply_is_heard_with_the_next():
    stop = dict(action="interrupt", cue=dict(barge_in=0.9, echo=0.05, action="interrupt"), onset_ms=320.0,
                read_ms=500, audio_end_ms=820.0)
    voiced = [False] * 20 + [True] * 25 + [False] * 15 + [True] * 10
    session, events = call(FakeEngine([SURE, SURE]), voiced, 90, agent=lambda i: i <= 34, overlap={30: stop})
    assert len(of(events, "interrupt")) == 1 and [e["turn"] for e in of(events, "reply")] == [1, 2]
    one, two, both = session.turn_audio(1, 1), session.turn_audio(2, 2), session.turn_audio(1, 2)
    assert packets(one)[0] == 7  # 100 ms before the reported 320 ms interruption onset
    assert packets(two)[0] > packets(one)[-1] and packets(two)[-1] > packets(one)[-1]
    assert both == one + two


def test_greeting_cancels_preexisting_pause_and_retried_turn_excludes_idle_audio():
    # 32 ms replay of the greeting / aborted reply pattern in the 22:23 call.
    voiced = [False] * 4 + [True] * 7 + [False] * 69 + [True] * 5 + [False] * 41 + [True] * 90
    session, events = call(FakeEngine([Cue(action="wait"), SURE, SURE]), voiced, 230,
                           agent=lambda i: 22 <= i <= 80)
    assert [e["t"] for e in of(events, "reply")] == [2944, 7136]
    both = session.turn_audio(1, 2)
    assert packets(both) == list(range(81, 90)) + list(range(110, 221))
    assert len(both) / 32 == 3832


def test_short_interruption_confirmed_after_voice_ended_can_still_get_a_reply():
    decision = dict(action="interrupt", cue=dict(barge_in=0.9, echo=0.05), onset_ms=320,
                    read_ms=500, audio_end_ms=820)
    session, events = call(FakeEngine([SURE]), [False] * 10 + [True] * 8, 60,
                           agent=lambda i: i <= 27, overlap={26: decision})
    assert len(of(events, "reply")) == 1
    assert set(range(11, 19)).issubset(packets(session.turn_audio(1, 1)))


def test_the_tape_is_cut_but_a_long_turn_stays_whole_up_to_its_limit():
    session = cs.ConsoleSession(FakeEngine([SURE]), FakeDetector([True] * 3400 + [False] * 40))
    events = []
    for _ in range(3440):                                # 110 seconds: more than the tape keeps
        events += session.push(QUIET, QUIET, False)[1]
    assert of(events, "reply")[0]["turn"] == 1 and len(session.tape) <= cs.TAPE + cs.TAPE // 9
    assert len(session.turn_audio(1, 1)) == 2 * cs.LONGEST_TURN


def test_the_console_sends_the_turns_audio_to_speech_to_text(tmp_path):
    net = Net((200, dict(text="Hello", language_code="eng")))
    session, _ = call(FakeEngine([SURE]), [False] * 30 + [True] * 10, 60)
    room = console.Console(root=tmp_path, agent=desk(net, elevenlabs=EARS))
    room.sessions = {"s": session}
    assert room.hear("s", dict(first=1, last=1))["text"] == "Hello"
    assert session.turn_audio(1, 1) in net.calls[0]["body"]
    with pytest.raises(LookupError, match="ended"):
        room.hear("other", dict(first=1, last=1))
    for payload in (dict(first=1), dict(first="1", last=1), dict(first=True, last=1), None):
        with pytest.raises(ValueError):
            room.hear("s", payload)


def test_the_server_never_sends_a_key_back_and_refuses_other_sites(tmp_path):
    net = Net((200, b"\x01\x00" * 400), (500, dict(detail=dict(message=f"boom {EARS}"))))
    server = console.serve(0, console.Console(root=tmp_path, agent=desk(net)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(path, payload=None, origin=None):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                         data=None if payload is None else json.dumps(payload).encode())
        request.add_header("Origin", origin or f"http://localhost:{port}")
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, answer.read(), answer.headers.get("Content-Type")
        except urllib.error.HTTPError as error:
            return error.code, error.read(), error.headers.get("Content-Type")

    try:
        status, body, _ = ask("/api/agent")
        assert status == 200 and json.loads(body)["keys"] == dict(elevenlabs=False, gemini=False, openai=False,
                                                                  vertex=False)
        assert json.loads(body)["defaults"]["tts_model"] == "eleven_flash_v2_5"
        assert ask("/api/agent/keys", dict(elevenlabs=EARS), origin="http://evil.example")[0] == 403
        assert json.loads(ask("/api/agent")[1])["keys"]["elevenlabs"] is False
        status, body, _ = ask("/api/agent/keys", dict(elevenlabs=EARS))
        assert status == 200 and json.loads(body) == dict(
            keys=dict(elevenlabs=True, gemini=False, openai=False, vertex=False), vertex_project=None)
        assert EARS.encode() not in body and EARS.encode() not in ask("/api/agent")[1]
        status, body, kind = ask("/api/agent/speak", dict(text="Hello."))
        assert (status, body, kind) == (200, b"\x01\x00" * 400, "application/octet-stream")
        status, body, _ = ask("/api/agent/speak", dict(text="Hello."))
        assert status == 502 and json.loads(body) == dict(error="ElevenLabs answered HTTP 500: boom [key]",
                                                          provider="elevenlabs")
        status, body, _ = ask("/api/agent/think", dict(turn=1, text="Hi"))
        assert status == 400 and "Add your Gemini API key" in json.loads(body)["error"]
        assert ask("/api/agent/reset", {})[0] == 200
        assert ask("/api/agent/hear?sid=none", dict(first=1, last=1))[0] == 404
    finally:
        server.shutdown()
        server.server_close()
