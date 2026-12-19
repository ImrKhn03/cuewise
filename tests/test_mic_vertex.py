"""Vertex AI in the mic console's agent mode: reading a service-account key file, signing in with it, and what
Vertex AI is sent. The key is made here at test time and belongs to no account."""
import base64
import hashlib
import json
import random
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mic_console"))

import agent as ag  # noqa: E402
import providers as pv  # noqa: E402
import server as console  # noqa: E402
import vertex as vx  # noqa: E402
from test_mic_agent import EARS, Net  # noqa: E402

TOKEN = "ya29.made-up-token-0123456789"
SIGNED_IN = (200, dict(access_token=TOKEN, expires_in=3599, token_type="Bearer"))
SMALL = [p for p in range(3, 2000, 2) if all(p % q for q in range(3, int(p ** 0.5) + 1, 2))]
HOST = "https://aiplatform.googleapis.com"
MODEL_PATH = "/v1/projects/demo-project-123/locations/{0}/publishers/google/models/{1}:generateContent"


@pytest.fixture(autouse=True)
def plain_requests(monkeypatch):
    """These tests are about the plain requests. Streams are in test_mic_stream.py."""
    monkeypatch.setattr(pv.Client, "streaming", False)


def prime(bits, rng):
    while True:
        n = rng.getrandbits(bits) | (3 << (bits - 2)) | 1       # the two top bits: the product has twice the bits
        if any(n % p == 0 for p in SMALL):
            continue
        d, s = n - 1, 0
        while d % 2 == 0:
            d, s = d // 2, s + 1
        for _ in range(8):                                       # Miller-Rabin
            x = pow(rng.randrange(2, n - 1), d, n)
            if x in (1, n - 1):
                continue
            for _ in range(s - 1):
                x = x * x % n
                if x == n - 1:
                    break
            else:
                break
        else:
            return n


def der(tag, content):
    size = len(content)
    raw = size.to_bytes((size.bit_length() + 7) // 8 or 1, "big")
    return bytes([tag]) + (bytes([size]) if size < 128 else bytes([0x80 | len(raw)]) + raw) + content


def whole(value):
    return der(0x02, value.to_bytes(value.bit_length() // 8 + 1, "big"))


def pem(body, label="PRIVATE KEY"):
    text = base64.b64encode(body).decode()
    lines = "\n".join(text[i:i + 64] for i in range(0, len(text), 64))
    return f"-----BEGIN {label}-----\n{lines}\n-----END {label}-----\n"


def wrapped(inner, kind=vx.RSA):
    return der(0x30, whole(0) + der(0x30, der(0x06, kind) + der(0x05, b"")) + der(0x04, inner))


@pytest.fixture(scope="module")
def made():
    rng = random.Random(20261218)
    p, q = prime(1024, rng), prime(1024, rng)
    n, e = p * q, 65537
    d = pow(e, -1, (p - 1) * (q - 1))
    inner = der(0x30, b"".join(whole(v) for v in (0, n, e, d, p, q, d % (p - 1), d % (q - 1), pow(q, -1, p))))
    return dict(n=n, e=e, d=d, inner=inner, pkcs1=pem(inner, "RSA PRIVATE KEY"), pkcs8=pem(wrapped(inner)))


def key_file(made, **changes):
    data = dict(type="service_account", project_id="demo-project-123",
                private_key_id="0123456789abcdef0123456789abcdef01234567", private_key=made["pkcs8"],
                client_email="voice@demo-project-123.iam.gserviceaccount.com", client_id="100000000000000000000",
                token_uri="https://oauth2.googleapis.com/token", universe_domain="googleapis.com")
    data.update(changes)
    return json.dumps({name: value for name, value in data.items() if value is not None}, indent=2)


def session(made):
    return vx.Session(vx.ServiceAccount.parse(key_file(made)))


def answered(text, **more):
    return 200, dict(candidates=[dict(content=dict(role="model", parts=[dict(text=text, **more)]), finishReason="STOP")])


def unpadded(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def test_a_key_file_is_read_in_both_key_forms_and_nothing_printed_shows_the_key(made):
    account = vx.ServiceAccount.parse(key_file(made))
    assert (account.email, account.project) == ("voice@demo-project-123.iam.gserviceaccount.com", "demo-project-123")
    assert account.key_id == "0123456789abcdef0123456789abcdef01234567"
    assert account.key == (made["n"], made["e"], made["d"])
    assert vx.ServiceAccount.parse(key_file(made, private_key=made["pkcs1"], private_key_id=None)).key == account.key
    assert vx.ServiceAccount.parse(key_file(made, token_uri=None, universe_domain=None)).project == "demo-project-123"
    for shown in (repr(account), str(account), repr(vx.Session(account)), repr(ag.Keys({}))):
        assert str(made["d"]) not in shown and "PRIVATE" not in shown and str(made["n"]) not in shown


def test_a_file_that_is_not_a_usable_key_is_refused_without_quoting_it(made):
    body = made["pkcs8"].split("\n")[1]
    small = der(0x30, b"".join(whole(v) for v in (0, 3233, 17, 2753)))
    bad = {
        "not JSON": "{" + body,
        "a list": json.dumps([body]),
        "a user sign-in": key_file(made, type="authorized_user"),
        "no email": key_file(made, client_email=None),
        "odd email": key_file(made, client_email="voice at example"),
        "odd project": key_file(made, project_id="../other"),
        "another sign-in address": key_file(made, token_uri="https://example.com/token"),
        "another cloud": key_file(made, universe_domain="example.cloud"),
        "no key": key_file(made, private_key=None),
        "key is not PEM": key_file(made, private_key=body),
        "key is not base64": key_file(made, private_key=made["pkcs8"].replace(body, "!" + body[1:])),
        "key is cut short": key_file(made, private_key=pem(wrapped(made["inner"])[:600])),
        "key is not RSA": key_file(made, private_key=pem(wrapped(made["inner"], bytes.fromhex("2a8648ce3d0201")))),
        "key is too short": key_file(made, private_key=pem(wrapped(small))),
        "too large": key_file(made, client_id="1" * vx.LARGEST),
        "not text": 7,
        "empty": "",
    }
    for name, text in bad.items():
        with pytest.raises(ValueError) as caught:
            vx.ServiceAccount.parse(text)
        assert body[:24] not in str(caught.value) and len(str(caught.value)) < 160, name
    with pytest.raises(ValueError, match="service-account key file"):
        vx.ServiceAccount.parse(key_file(made, type="authorized_user"))
    with pytest.raises(ValueError, match="not an RSA key"):
        vx.ServiceAccount.parse(bad["key is not RSA"])


def test_a_signature_is_the_padded_digest_raised_to_the_private_exponent(made):
    key, message = (made["n"], made["e"], made["d"]), b"header.claims"
    signature = vx.sign(key, message)
    opened = pow(int.from_bytes(signature, "big"), made["e"], made["n"]).to_bytes(256, "big")
    assert len(signature) == 256 and opened[:2] == b"\x00\x01" and set(opened[2:204]) == {0xFF}
    assert opened[204:] == b"\x00" + vx.SHA256 + hashlib.sha256(message).digest()
    with pytest.raises(ValueError, match="cannot be read"):
        vx.sign((made["n"], made["e"], made["d"] + 2), message)


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl command")
def test_openssl_accepts_our_signature_made_with_a_key_openssl_wrote(tmp_path):
    key, public, message, signature = (tmp_path / name for name in ("key.pem", "public.pem", "message", "signature"))
    run = lambda *words: subprocess.run(["openssl", *words], capture_output=True, text=True, timeout=60)  # noqa: E731
    assert run("genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(key)).returncode == 0
    assert run("pkey", "-in", str(key), "-pubout", "-out", str(public)).returncode == 0
    message.write_bytes(b"a statement to sign")
    signature.write_bytes(vx.sign(vx.private_key(key.read_text()), message.read_bytes()))
    checked = run("dgst", "-sha256", "-verify", str(public), "-signature", str(signature), str(message))
    assert checked.returncode == 0 and "Verified OK" in checked.stdout
    signature.write_bytes(vx.sign(vx.private_key(key.read_text()), b"another statement"))
    assert run("dgst", "-sha256", "-verify", str(public), "-signature", str(signature), str(message)).returncode != 0


def test_signing_in_sends_a_signed_statement_and_the_token_is_kept_until_it_is_nearly_over(made, monkeypatch):
    monkeypatch.setattr(vx.Vertex, "levels", {})
    now, turns = [1_800_000_000.0], [dict(user="Hi", agent=None)]
    net = Net(SIGNED_IN, answered("Hello."), answered("Again."), SIGNED_IN, answered("Later."))
    client = vx.Vertex(session(made), net, "global", lambda: now[0])
    assert client.reply("gemini-4-hydrogen", "Be brief.", turns)[0] == "Hello."
    first, second = net.calls
    assert (first["method"], first["url"]) == ("POST", "https://oauth2.googleapis.com/token")
    assert first["headers"] == {"Content-Type": "application/x-www-form-urlencoded"}
    form = urllib.parse.parse_qs(first["body"].decode())
    assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"] and set(form) == {"grant_type", "assertion"}
    header, claims, signature = form["assertion"][0].split(".")
    assert json.loads(unpadded(header)) == dict(alg="RS256", typ="JWT", kid="0123456789abcdef0123456789abcdef01234567")
    assert json.loads(unpadded(claims)) == dict(
        iss="voice@demo-project-123.iam.gserviceaccount.com", scope="https://www.googleapis.com/auth/cloud-platform",
        aud="https://oauth2.googleapis.com/token", iat=1_799_999_990, exp=1_800_003_590)
    opened = pow(int.from_bytes(unpadded(signature), "big"), made["e"], made["n"]).to_bytes(256, "big")
    assert opened.endswith(hashlib.sha256(f"{header}.{claims}".encode()).digest())
    assert second["url"] == HOST + MODEL_PATH.format("global", "gemini-4-hydrogen")
    assert second["headers"] == {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
    assert net.sent(1) == dict(contents=[dict(role="user", parts=[dict(text="Hi")])],
                               systemInstruction=dict(parts=[dict(text="Be brief.")]),
                               generationConfig=dict(thinkingConfig=dict(thinkingLevel="LOW")))
    secret = made["pkcs8"].split("\n")[1][:40].encode()
    assert all(secret not in call["body"] and str(made["d"]).encode() not in call["body"] for call in net.calls)
    now[0] += 3200                                               # 399 s of the token left: still used
    assert client.reply("gemini-4-hydrogen", "Be brief.", turns)[0] == "Again." and len(net.calls) == 3
    now[0] += 200                                                # 199 s left: sign in again first
    assert client.reply("gemini-4-hydrogen", "Be brief.", turns)[0] == "Later."
    assert [call["url"].split("/")[2] for call in net.calls[3:]] == ["oauth2.googleapis.com", "aiplatform.googleapis.com"]


def test_a_location_picks_the_address_and_an_odd_one_is_refused(made, monkeypatch):
    monkeypatch.setattr(vx.Vertex, "levels", {})
    net = Net(SIGNED_IN, answered("Hallo."))
    vx.Vertex(session(made), net, "europe-west4").reply("gemini-3.8-flash", "s", [dict(user="Hi", agent=None)])
    assert net.calls[1]["url"] == ("https://europe-west4-aiplatform.googleapis.com"
                                   + MODEL_PATH.format("europe-west4", "gemini-3.8-flash"))
    assert net.sent(1)["generationConfig"] == dict(thinkingConfig=dict(thinkingLevel="MINIMAL"))
    for odd in ("us central1", "evil.example/x", "a", "", "US-CENTRAL1", "global@evil.example", None, "x" * 40):
        with pytest.raises(ValueError, match="location"):
            vx.Vertex(session(made), net, odd)
    assert len(net.calls) == 2


def test_vertex_is_sent_its_own_turns_unchanged_and_reads_only_the_spoken_text(made, monkeypatch):
    monkeypatch.setattr(vx.Vertex, "levels", {})
    own = dict(model="gemini-4-hydrogen", parts=[dict(text="Hello!", thoughtSignature="c2ln")])
    earlier = [dict(user="Hi", agent="Hello!", raw=own, by="vertex"),
               dict(user="And?", agent="Yes.", raw=dict(model="gemini-3.8-flash", parts=[dict(text="Yes.")]), by="vertex"),
               dict(user="Sure?", agent="Sure.", raw=[dict(type="model_output")], by="gemini"),
               dict(user="Weather?", agent=None)]
    reply = (200, dict(candidates=[dict(finishReason="STOP", content=dict(role="model", parts=[
        dict(text="Let me think.", thought=True), dict(text="It is "), dict(text=" sunny.\n", thoughtSignature="bmV3")]))]))
    net = Net(SIGNED_IN, reply)
    text, raw = vx.Vertex(session(made), net).reply("gemini-4-hydrogen", "Be brief.", earlier)
    assert text == "It is sunny." and raw == dict(model="gemini-4-hydrogen", parts=reply[1]["candidates"][0]["content"]["parts"])
    said = lambda role, words: dict(role=role, parts=[dict(text=words)])  # noqa: E731
    assert net.sent(1)["contents"] == [said("user", "Hi"), dict(role="model", parts=own["parts"]), said("user", "And?"),
                                       said("model", "Yes."), said("user", "Sure?"), said("model", "Sure."),
                                       said("user", "Weather?")]
    for answer, why in (((200, dict(candidates=[dict(finishReason="SAFETY")])), "SAFETY"),
                        ((200, dict(promptFeedback=dict(blockReason="PROHIBITED_CONTENT"))), "PROHIBITED_CONTENT"),
                        ((200, dict(candidates=[])), "unknown"), ((200, []), "unknown")):
        with pytest.raises(pv.ProviderError, match=f"no text .reason: {why}"):
            vx.Vertex(session(made), Net(SIGNED_IN, answer)).reply("gemini-4-hydrogen", "s", earlier)


def test_vertex_is_asked_for_the_least_thinking_a_model_accepts(made, monkeypatch):
    monkeypatch.setattr(vx.Vertex, "levels", {})
    refusal = (400, dict(error=dict(code=400, message="thinkingLevel is not supported by this model", status="INVALID_ARGUMENT")))
    level = lambda net, index: net.sent(index).get("generationConfig", {}).get("thinkingConfig", {}).get("thinkingLevel")  # noqa: E731
    held, turns = session(made), [dict(user="Hi", agent=None)]
    net = Net(SIGNED_IN, refusal, answered("Fine."), answered("Again."))
    assert vx.Vertex(held, net).reply("gemini-3.5-flash", "s", turns)[0] == "Fine."
    assert vx.Vertex(held, net).reply("gemini-3.5-flash", "s", turns)[0] == "Again."
    assert [level(net, index) for index in (1, 2, 3)] == ["MINIMAL", "LOW", "LOW"]
    four = Net(refusal, answered("Plain."), answered("Still plain."))
    assert vx.Vertex(held, four).reply("gemini-4-hydrogen", "s", turns)[0] == "Plain."
    assert vx.Vertex(held, four).reply("gemini-4-hydrogen", "s", turns)[0] == "Still plain."
    assert [level(four, index) for index in range(3)] == ["LOW", None, None]
    other = Net((400, dict(error=dict(message="Publisher Model was not found"))))
    with pytest.raises(pv.ProviderError, match="Vertex AI answered HTTP 400: Publisher Model was not found"):
        vx.Vertex(held, other).reply("gemini-9", "s", turns)
    assert len(other.calls) == 1


def test_a_refusal_is_reported_without_the_token_or_the_statement(made, monkeypatch):
    monkeypatch.setattr(vx.Vertex, "levels", {})
    turns = [dict(user="Hi", agent=None)]
    refused = Net((400, dict(error="invalid_grant", error_description="Invalid JWT Signature.")))
    with pytest.raises(pv.ProviderError) as caught:
        vx.Vertex(session(made), refused).reply("gemini-4-hydrogen", "s", turns)
    assert str(caught.value) == "Google refused the Vertex AI key file (HTTP 400): invalid_grant: Invalid JWT Signature."
    assert caught.value.status == 400 and caught.value.provider == "vertex"
    for answer in (OSError("no route to host"), (200, b"<html>"), (200, dict(token_type="Bearer")), (503, b"")):
        with pytest.raises(pv.ProviderError, match="Google (sign-in could not be reached|refused the Vertex AI key file)"):
            vx.Vertex(session(made), Net(answer)).models()
    echoed = Net((400, dict(error="invalid_request", error_description="Bad assertion eyJhbGciOiJSUzI1NiJ9.eyJpc3MiOiJ4In0.c2lnbmF0dXJl")))
    with pytest.raises(pv.ProviderError) as caught:
        vx.Vertex(session(made), echoed).models()
    assert "eyJ" not in str(caught.value) and "[key]" in str(caught.value)
    held = session(made)
    net = Net(SIGNED_IN, (403, dict(error=dict(message=f"Permission denied for token {TOKEN} on aiplatform.endpoints.predict"))),
              (401, dict(error=dict(message="Request had invalid authentication credentials."))), SIGNED_IN, answered("Back."))
    with pytest.raises(pv.ProviderError) as caught:
        vx.Vertex(held, net).reply("gemini-4-hydrogen", "s", turns)
    assert caught.value.status == 403 and TOKEN not in str(caught.value) and "Permission denied" in str(caught.value)
    with pytest.raises(pv.ProviderError, match="HTTP 401"):
        vx.Vertex(held, net).reply("gemini-4-hydrogen", "s", turns)
    assert held.token == ""                                      # a refused token is dropped: the next request signs in again
    assert vx.Vertex(held, net).reply("gemini-4-hydrogen", "s", turns)[0] == "Back." and len(net.calls) == 5


def test_the_agent_takes_a_key_file_from_the_page_or_from_googles_usual_variable(made, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(vx.Vertex, "levels", {})
    keys = ag.Keys({})
    with pytest.raises(ag.MissingKey, match="Add your Vertex AI key file in Settings"):
        keys.get("vertex")
    assert keys.update({"vertex": key_file(made)})["vertex"] is True and keys.project() == "demo-project-123"
    kept = keys.get("vertex")
    for bad in ("{", key_file(made, type="authorized_user"), 5, ""):
        with pytest.raises(ValueError):
            keys.update({"vertex": bad})
    assert keys.get("vertex") is kept and "PRIVATE" not in repr(keys) and str(made["d"]) not in repr(keys)
    net = Net(SIGNED_IN, answered("Hello."), answered("Hallo."), SIGNED_IN)
    desk = ag.Agent(keys, net)
    assert desk.status()["vertex_project"] == "demo-project-123" and desk.status()["defaults"]["models"]["vertex"]
    assert desk.think(dict(turn=1, text="Hi", provider="vertex"))["text"] == "Hello."
    assert net.calls[1]["url"] == HOST + MODEL_PATH.format("global", "gemini-4-hydrogen")
    assert desk.think(dict(turn=2, text="Hi", provider="vertex", model="gemini-3.8-flash", location="europe-west4"))["text"] == "Hallo."
    assert net.calls[2]["url"].startswith("https://europe-west4-aiplatform.googleapis.com/v1/projects/demo-project-123/")
    assert [turn["by"] for turn in desk.turns] == ["vertex", "vertex"] and desk.turns[0]["raw"]["model"] == "gemini-4-hydrogen"
    for odd in ("us central1", "evil.example", 5):
        with pytest.raises(ValueError, match="Vertex AI location"):
            desk.think(dict(turn=3, text="Hi", provider="vertex", location=odd))
    assert len(net.calls) == 3
    assert desk.options()["models"]["vertex"] == list(vx.MODELS) and len(net.calls) == 3    # the token is still good
    refused = ag.Agent(ag.Keys({}), Net((400, dict(error="invalid_grant", error_description="Invalid JWT Signature."))))
    refused.keys.update({"vertex": key_file(made)})
    found = refused.options()
    assert found["models"]["vertex"] == [] and "Invalid JWT Signature" in found["problems"]["vertex"]
    assert keys.update({"vertex": None})["vertex"] is False and keys.project() is None
    path = tmp_path / "key.json"
    path.write_text(key_file(made))
    assert ag.Keys({"GOOGLE_APPLICATION_CREDENTIALS": f" {path} "}).project() == "demo-project-123"
    path.write_text(key_file(made, type="authorized_user"))
    for value in (str(path), str(tmp_path / "missing.json"), str(tmp_path)):
        assert ag.Keys({"GOOGLE_APPLICATION_CREDENTIALS": value}).status()["vertex"] is False
    noted = capsys.readouterr().err
    assert noted.count("GOOGLE_APPLICATION_CREDENTIALS was not used") == 3 and "PRIVATE" not in noted


def test_the_server_takes_a_key_file_and_never_sends_it_back(made, tmp_path):
    net = Net(SIGNED_IN, answered("Hello."))
    server = console.serve(0, console.Console(root=tmp_path, agent=ag.Agent(ag.Keys({}), net)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(path, payload=None):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                         data=None if payload is None else json.dumps(payload).encode())
        request.add_header("Origin", f"http://localhost:{port}")
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    try:
        status, body = ask("/api/agent/keys", dict(vertex="{}"))
        assert status == 400 and b"service-account key file" in body
        status, body = ask("/api/agent/keys", dict(vertex=key_file(made), elevenlabs=EARS))
        assert status == 200 and json.loads(body) == dict(
            keys=dict(elevenlabs=True, gemini=False, openai=False, vertex=True), vertex_project="demo-project-123")
        status, body = ask("/api/agent")
        shown = json.loads(body)
        assert shown["vertex_project"] == "demo-project-123" and shown["defaults"]["location"] == "global"
        status, thought = ask("/api/agent/think", dict(turn=1, text="Hi", provider="vertex"))
        assert status == 200 and json.loads(thought)["text"] == "Hello."
        secret = made["pkcs8"].split("\n")[1][:40].encode()
        for seen in (body, thought, ask("/api/agent/options", {})[1]):
            assert secret not in seen and b"PRIVATE" not in seen and TOKEN.encode() not in seen
        status, body = ask("/api/agent/keys", dict(vertex=None))
        assert status == 200 and json.loads(body)["keys"]["vertex"] is False and json.loads(body)["vertex_project"] is None
    finally:
        server.shutdown()
        server.server_close()
