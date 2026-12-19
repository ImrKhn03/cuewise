"""The mic console's streamed replies and voice (time to first token, first audio byte), its masking of personal
data in a turn's recording, and its speaking-pace hint."""
import base64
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
import privacy  # noqa: E402
import providers as pv  # noqa: E402
import server as console  # noqa: E402
import vertex as vx  # noqa: E402
from test_mic_agent import EARS, GOOGLE, OPEN, Net, desk, said  # noqa: E402

VOICE = "JBFqnCBsd6RMkjVDRZzb"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(pv.Client, "streaming", True)
    for kind, name, value in ((pv.Gemini, "levels", {}), (pv.Gemini, "unstreamed", set()), (pv.OpenAI, "plain", set()),
                              (pv.OpenAI, "unstreamed", set()), (vx.Vertex, "levels", {}), (vx.Vertex, "unstreamed", set())):
        monkeypatch.setattr(kind, name, value)


def sse(*events):
    return 200, "".join(f"event: message\r\ndata: {json.dumps(event)}\r\n\r\n" for event in events).encode() + b"data: [DONE]\n\n"


def test_a_stream_is_read_event_by_event_and_unfinished_pieces_wait():
    whole = sse(dict(a=1), dict(b=[2]))[1] + b"data: not json\n\n: a comment\n\ndata: [1, 2]\n\n"
    assert pv.events(whole) == [dict(a=1), dict(b=[2])]
    assert pv.events(whole[:20]) == [] and pv.events(b"") == [] and pv.events(b'{"plain": "json"}') == []
    assert pv.events(b'data: {"a":\ndata: 1}\n\n') == [dict(a=1)]


def test_gemini_openai_and_vertex_replies_are_streamed_and_timed(monkeypatch):
    ticks = iter(range(0, 10_000, 250))
    monkeypatch.setattr(pv.time, "perf_counter", lambda: next(ticks) / 1000)
    turns = [dict(user="Hi", agent="Hello!", raw=[dict(type="model_output")], by="gemini"), dict(user="Weather?", agent=None)]
    net = Net(sse(dict(event_type="interaction.created"), dict(event_type="step.delta", delta=dict(type="thought_summary", text="hm")),
                  dict(event_type="step.delta", index=1, delta=dict(type="text", text="It is ")),
                  dict(event_type="step.delta", index=1, delta=dict(type="text", text="sunny.")),
                  dict(event_type="interaction.completed", interaction=dict(status="completed"))))
    writer = pv.Gemini(GOOGLE, net)
    assert writer.reply("gemini-4-hydrogen", "Be brief.", turns) == ("It is sunny.", None)
    assert net.sent()["stream"] is True and net.sent()["generation_config"] == dict(thinking_level="low")
    assert net.calls[0]["streamed"] and writer.first_ms == 250

    net = Net(sse(dict(type="response.created"), dict(type="response.output_text.delta", delta=""),
                  dict(type="response.output_text.delta", delta="It is"), dict(type="response.output_text.delta", delta=" sunny."),
                  dict(type="response.completed", response=dict(status="completed"))))
    writer = pv.OpenAI(OPEN, net)
    assert writer.reply("gpt-6-luna", "Be brief.", turns) == ("It is sunny.", None)
    assert net.sent()["stream"] is True and net.sent()["reasoning"] == dict(effort="low") and writer.first_ms is not None

    part = lambda **fields: dict(candidates=[dict(content=dict(role="model", parts=[fields]))])  # noqa: E731
    net = Net((200, dict(access_token="ya29.made-up-token-0123456789", expires_in=3599)),
              sse(part(text="thinking", thought=True), part(text="It is "), part(text="sunny.", thoughtSignature="c2ln")))
    account = vx.ServiceAccount("voice@demo.iam.gserviceaccount.com", "demo-project-123", None, (0, 0, 0))
    monkeypatch.setattr(vx, "sign", lambda key, message: b"signature")
    writer = vx.Vertex(vx.Session(account), net)
    assert writer.reply("gemini-4-hydrogen", "Be brief.", turns) == ("It is sunny.", None)
    assert net.calls[1]["url"].endswith("/publishers/google/models/gemini-4-hydrogen:streamGenerateContent?alt=sse")
    assert "stream" not in net.sent(1) and writer.first_ms is not None


def test_a_stream_without_text_or_a_refused_one_falls_back_to_the_plain_request_and_is_remembered():
    turns = [dict(user="Hi", agent=None)]
    net = Net(sse(dict(event_type="interaction.completed")), said("Plain."), said("Again."))
    writer = pv.Gemini(GOOGLE, net)
    assert writer.reply("gemini-4-hydrogen", "s", turns)[0] == "Plain." and writer.first_ms is None
    assert writer.reply("gemini-4-hydrogen", "s", turns)[0] == "Again."
    assert [call["streamed"] for call in net.calls] == [True, False, False] and "stream" not in net.sent(1)
    done = dict(status="completed", output=[dict(type="message", content=[dict(type="output_text", text="Plain.")])])
    net = Net((404, dict(error=dict(message="streaming is not available"))), (200, done))
    assert pv.OpenAI(OPEN, net).reply("gpt-x", "s", turns)[0] == "Plain." and "gpt-x" in pv.OpenAI.unstreamed
    with pytest.raises(pv.ProviderError, match="HTTP 401"):
        pv.OpenAI(OPEN, Net((401, dict(error=dict(message="Incorrect API key"))))).reply("gpt-y", "s", turns)
    refusal = (400, dict(error=dict(message="thinking_level is not supported by this model")))
    net = Net(refusal, sse(dict(event_type="step.delta", delta=dict(type="text", text="Fine."))))
    assert pv.Gemini(GOOGLE, net).reply("gemini-4-neon", "s", turns)[0] == "Fine."
    assert "generation_config" not in net.sent(1) and net.sent(1)["stream"] is True and pv.Gemini.levels["gemini-4-neon"] is None


def test_the_agent_reports_the_time_to_the_first_token():
    net = Net(sse(dict(event_type="step.delta", delta=dict(type="text", text="Hello."))), said("Plain."))
    agent = desk(net, gemini=GOOGLE)
    first = agent.think(dict(turn=1, text="Hi"))
    assert first["text"] == "Hello." and isinstance(first["first_ms"], int) and first["first_ms"] <= first["ms"]
    pv.Client.streaming = False
    assert agent.think(dict(turn=2, text="Hi"))["first_ms"] is None
    assert [turn["raw"] for turn in agent.turns] == [None, said("Plain.")[1]["steps"]]


def test_the_voice_is_asked_for_as_a_stream_and_passed_on_piece_by_piece(tmp_path):
    audio = bytes(range(256)) * 10
    pieces, net = [], Net((200, audio), (200, audio), (200, b"\x01\x00" * 200), (401, dict(detail=dict(message="Invalid API key"))),
                          (200, audio))
    assert pv.ElevenLabs(EARS, net).speak("Hi.", VOICE, "eleven_flash_v2_5", 1.1, pieces.append) == audio
    assert net.calls[0]["url"] == f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}/stream?output_format=pcm_16000"
    assert net.sent(0) == dict(text="Hi.", model_id="eleven_flash_v2_5", voice_settings=dict(speed=1.1))
    assert b"".join(pieces) == audio and len(pieces) == 2
    server = console.serve(0, console.Console(root=tmp_path, agent=desk(net, elevenlabs=EARS)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(payload):
        request = urllib.request.Request(f"http://127.0.0.1:{port}/api/agent/speak", data=json.dumps(payload).encode())
        request.add_header("Origin", f"http://localhost:{port}")
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, answer.headers.get("Transfer-Encoding"), answer.read()
        except urllib.error.HTTPError as error:
            return error.code, None, error.read()

    try:
        assert ask(dict(text="Hi.")) == (200, "chunked", audio)
        assert ask(dict(text="Hi.")) == (200, None, b"\x01\x00" * 200)       # too short to stream: sent whole
        status, _, body = ask(dict(text="Hi."))
        assert status == 502 and b"Invalid API key" in body
        for speed in (0.5, 1.5, "fast", True):
            assert ask(dict(text="Hi.", speed=speed))[0] == 400
        assert ask(dict(text="Hi.", speed=0.9))[0] == 200 and net.sent()["voice_settings"] == dict(speed=0.9)
    finally:
        server.shutdown()
        server.server_close()


TEXT = "My card is 4242 4343, thanks John. Darn!"
TIMES = [("My", 0.10, 0.30), ("card", 0.32, 0.60), ("is", 0.62, 0.75), ("4242", 0.80, 1.20), ("4343,", 1.25, 1.70),
         ("thanks", 1.80, 2.10), ("John.", 2.15, 2.50), ("Darn!", 2.60, 2.90)]


def scribe(times=TIMES, **more):
    words = []
    for text, start, end in times:
        words += [dict(text=text, type="word", start=start, end=end), dict(text=" ", type="spacing", start=end, end=end)]
    return 200, dict(text=TEXT, language_code="eng", words=words[:-1], **more)


def test_personal_words_are_muted_and_listed_words_bleeped_in_the_turns_recording():
    john = dict(text="John", entity_type="person_name", start_char=TEXT.index("John"), end_char=TEXT.index("John") + 4)
    net, pcm = Net(scribe(entities=[john])), np.full(48000, 1000, dtype="<i2").tobytes()
    heard = desk(net, elevenlabs=EARS).hear(pcm, dict(mask=dict(detect="pii", bleep=["darn"], padding_ms=50), pace=True))
    assert b'name="entity_detection"\r\n\r\npii\r\n' in net.calls[0]["body"]
    kept = heard["kept"]
    assert heard["text"] == TEXT and kept["text"] == "My card is [masked] thanks [masked] [bleep]"
    assert (kept["muted"], kept["bleeped"], kept["withheld"]) == (3, 1, None)
    assert kept["masks"] == [dict(start=0.75, end=1.25, kind="mute"), dict(start=1.2, end=1.75, kind="mute"),
                             dict(start=2.1, end=2.55, kind="mute"), dict(start=2.55, end=2.95, kind="bleep")]
    audio = np.frombuffer(base64.b64decode(kept["recording"]), dtype="<i2")
    at = lambda seconds: int(seconds * 16000)  # noqa: E731
    assert len(audio) == 48000 and (audio[:at(0.75)] == 1000).all() and (audio[at(1.76):at(2.09)] == 1000).all()
    assert not audio[at(0.75):at(1.75)].any() and not audio[at(2.1):at(2.55)].any()
    beep = audio[at(2.56):at(2.94)]
    assert abs(int(beep.max()) - 4000) < 5 and abs(int(beep.min()) + 4000) < 5 and (audio[at(2.96):] == 1000).all()
    assert heard["pace"] == dict(words_per_minute=171, tts_speed=1.04)


def test_the_built_in_rule_needs_no_detection_and_an_untimed_word_withholds_the_recording():
    net, pcm = Net(scribe(), scribe([(t, None, None) if t == "4242" else (t, s, e) for t, s, e in TIMES]),
                   (200, dict(text=TEXT, language_code="eng", words=[])), scribe()), bytes(96000)
    agent = desk(net, elevenlabs=EARS)
    kept = agent.hear(pcm, dict(mask={}))["kept"]
    assert b"entity_detection" not in net.calls[0]["body"]
    assert kept["text"] == "My card is [masked] thanks John. Darn!" and kept["muted"] == 2 and kept["recording"]
    kept = agent.hear(pcm, dict(mask={}))["kept"]
    assert kept["recording"] is None and kept["withheld"] == "1 masked word had no timing" and kept["muted"] == 2
    kept = agent.hear(pcm, dict(mask={}))["kept"]
    assert kept["recording"] is None and kept["text"] == "[not reviewed]" and "no word timings" in kept["withheld"]
    plain = agent.hear(pcm, {})
    assert "kept" not in plain and "pace" not in plain
    rude = dict(type="offensive_language", start=TEXT.index("Darn"), end=len(TEXT))
    words = pv.ElevenLabs(EARS, Net(scribe())).transcribe(pcm, "scribe_v3")["words"]
    kept = privacy.review(pcm, dict(words=words, entities=[rude]), dict(bleep=[], padding_ms=0))
    assert kept["text"].endswith("John. [bleep]") and kept["masks"][-1] == dict(start=2.6, end=2.9, kind="bleep")
    assert privacy.pace(dict(words=words[:5])) is None


def test_masking_settings_are_checked_before_any_request():
    agent = desk(Net(), elevenlabs=EARS)
    for mask in ("yes", dict(detect="everything"), dict(bleep="darn"), dict(bleep=["two words"]), dict(bleep=["x"] * 201),
                 dict(padding_ms=-1), dict(padding_ms=501), dict(padding_ms=2.5), dict(padding_ms=True)):
        with pytest.raises(ValueError, match="mask"):
            agent.hear(bytes(64000), dict(mask=mask))
    assert privacy.options({}) is None and privacy.options(dict(mask=False)) is None
    assert privacy.options(dict(mask=dict(detect="all"))) == dict(detect="all", bleep=[], padding_ms=50)


def test_stream_token_and_timestamped_review_do_not_upload_a_second_copy():
    net = Net((200, dict(token="temporary-browser-session")))
    agent = desk(net, elevenlabs=EARS)
    assert agent.realtime() == dict(token="temporary-browser-session")
    assert net.calls[0]["url"].endswith("/v1/single-use-token/realtime_scribe")
    assert net.calls[0]["method"] == "POST"
    heard = dict(text="Hello Maya", words=[dict(text="Hello", start=0, end=.2),
                 dict(text="Maya", start=.3, end=.7)],
                 entities=[dict(entity_type="name", start_char=6, end_char=10)])
    request = dict(committed=heard, mask=dict(detect="pii"), pace=True)
    pcm = np.full(16000, 500, dtype="<i2").tobytes()
    result = agent.hear(pcm, request)
    assert result["kept"]["text"] == "Hello [masked]"
    masked = np.frombuffer(base64.b64decode(result["kept"]["recording"]), dtype="<i2")
    assert np.all(masked[5000:11000] == 0) and masked[100] == 500
    del heard["entities"]
    with pytest.raises(ValueError):
        agent.hear(pcm, request)
    assert len(net.calls) == 1


def test_only_the_first_complete_spoken_sentence_is_sent_early():
    def delta(text):
        return dict(event_type="step.delta", delta=dict(type="text", text=text))
    net = Net(sse(dict(event_type="step.delta", delta=dict(type="thought_summary", text="Hidden reasoning.")),
                  delta("Your booking is confirmed."), delta(" See you "), delta("tomorrow.")))
    agent = desk(net, google=GOOGLE)
    leads = []
    final = agent.think(dict(turn=1, text="Please confirm."), on_lead=leads.append)
    assert [l["text"] for l in leads] == ["Your booking is confirmed."]
    assert final["text"] == "Your booking is confirmed. See you tomorrow."
    assert agent.turns[0]["agent"] == final["text"]
