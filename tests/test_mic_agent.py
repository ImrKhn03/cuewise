"""Agent mode of the mic console, with a stand-in for the network: the keys, the account lists, and the settings a
call's Pipecat engine is started with. The keys here are made up."""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mic_console"))

import agent as ag  # noqa: E402
import providers as pv  # noqa: E402
import server as console  # noqa: E402

EARS, GOOGLE, OPEN = "el-key-12345678", "g-key-12345678", "sk-test-abcdefgh"


class Net:
    """Answers in order and keeps every request it was given."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, method, url, headers, body=None, timeout=30.0):
        self.calls.append(dict(method=method, url=url, headers=headers, body=body))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, payload = answer
        return status, payload if isinstance(payload, bytes) else json.dumps(payload).encode()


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


def test_an_error_never_shows_a_key():
    leak = dict(error=dict(message=f"Incorrect API key provided: {OPEN}. Also sk-proj-****wxyz and AIzaSyD-abc_123456"))
    for client in (pv.OpenAI(OPEN, Net((401, leak))), pv.Gemini(GOOGLE, Net((401, leak)))):
        with pytest.raises(pv.ProviderError) as caught:
            client.models()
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


def test_a_pipecat_call_gets_checked_settings_and_only_the_keys_it_needs():
    agent = desk(Net(), elevenlabs=EARS, gemini=GOOGLE, openai=OPEN)
    plain = agent.engine_settings({})
    assert plain["keys"] == dict(elevenlabs=EARS, gemini=GOOGLE)
    assert plain["agent"]["interruptions"] is True and plain["agent"]["pace"] is False
    chosen = agent.engine_settings(dict(provider="openai", model="gpt-6-luna", interruptions=False, pace=True,
                                        language="hi", greeting="Hello"))
    assert chosen["keys"] == dict(elevenlabs=EARS, openai=OPEN)
    assert {k: chosen["agent"][k] for k in ("provider", "model", "interruptions", "pace", "language", "greeting")} == dict(
        provider="openai", model="gpt-6-luna", interruptions=False, pace=True, language="hi", greeting="Hello")
    for payload in (dict(provider="other"), dict(model="bad model"), dict(model="m\r\nX-Evil: 1"), dict(prompt=""),
                    dict(voice="../../v1/models"), dict(tts_model="a b"), dict(language="english language"),
                    dict(interruptions="yes"), dict(pace=1), dict(greeting="x" * 501)):
        with pytest.raises(ValueError):
            agent.engine_settings(payload)
    with pytest.raises(ag.MissingKey, match="ElevenLabs"):
        desk(Net(), gemini=GOOGLE).engine_settings({})


def test_the_server_never_sends_a_key_back_and_refuses_other_sites(tmp_path):
    net = Net((500, dict(detail=dict(message=f"boom {EARS}"))), (200, []))
    server = console.serve(0, console.Console(root=tmp_path, agent=desk(net)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(path, payload=None, origin=None):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                         data=None if payload is None else json.dumps(payload).encode())
        request.add_header("Origin", origin or f"http://localhost:{port}")
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    try:
        status, body = ask("/api/agent")
        assert status == 200 and json.loads(body)["keys"] == dict(elevenlabs=False, gemini=False, openai=False,
                                                                  vertex=False)
        assert json.loads(body)["defaults"]["tts_model"] == "eleven_flash_v2_5"
        assert ask("/api/agent/keys", dict(elevenlabs=EARS), origin="http://evil.example")[0] == 403
        assert json.loads(ask("/api/agent")[1])["keys"]["elevenlabs"] is False
        status, body = ask("/api/agent/keys", dict(elevenlabs=EARS))
        assert status == 200 and json.loads(body) == dict(
            keys=dict(elevenlabs=True, gemini=False, openai=False, vertex=False), vertex_project=None)
        assert EARS.encode() not in body and EARS.encode() not in ask("/api/agent")[1]
        status, body = ask("/api/agent/options", {})
        assert status == 200 and json.loads(body)["problems"] == dict(voices="ElevenLabs answered HTTP 500: boom [key]")
        assert ask("/api/agent/pipecat?sid=none", {})[0] == 404
        for gone in ("hear", "think", "speak", "undo", "reset", "realtime", "warm"):
            assert ask(f"/api/agent/{gone}?sid=none", {})[0] == 404, gone
    finally:
        server.shutdown()
        server.server_close()
