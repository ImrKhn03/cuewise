"""The mic console's voice-engine plumbing: connections kept open between requests, single-use tokens for the
page's live connections, the reply streamed piece by piece, and a turn opened when the page stops the agent on
the caller's own words."""
import http.client
import http.server
import json
import sys
import threading
from pathlib import Path

import base64

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mic_console"))

import console_session as cs  # noqa: E402
import privacy  # noqa: E402
import providers as pv  # noqa: E402
from cuewise import Cue, Policy  # noqa: E402
from test_mic_agent import EARS, GOOGLE, Net, desk  # noqa: E402
from test_mic_console import QUIET, FakeDetector, FakeEngine, of  # noqa: E402
from test_mic_stream import sse  # noqa: E402


@pytest.fixture
def service(monkeypatch):
    """A local stand-in for a provider, reached through the pool as if it were HTTPS. It counts the connections
    it was given and can drop a connection silently after answering, as services do with idle ones."""
    seen, rules = [], dict(drop=False)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            seen.append(self.client_address[1])
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status = 302 if self.path == "/moved" else 200
            reply = json.dumps(dict(path=self.path, got=body.decode())).encode()
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "https://elsewhere.example/steal")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
            self.close_connection = rules["drop"]

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class Plain(http.client.HTTPConnection):
        def __init__(self, host, timeout=None, context=None):
            super().__init__(host, timeout=timeout)

    monkeypatch.setattr(pv.http.client, "HTTPSConnection", Plain)
    monkeypatch.setattr(pv, "_IDLE", {})
    yield f"https://127.0.0.1:{server.server_address[1]}", seen, rules
    server.shutdown()
    server.server_close()


def test_requests_to_one_service_share_a_kept_connection(service):
    base, seen, _ = service
    for i in range(3):
        status, data = pv.send("POST", base + f"/v1/x?n={i}", {"Content-Type": "application/json"}, b'{"a":1}')
        assert status == 200 and json.loads(data) == dict(path=f"/v1/x?n={i}", got='{"a":1}')
    assert len(seen) == 3 and len(set(seen)) == 1


def test_expired_socket_does_not_receive_the_next_turn(service):
    base, seen, _ = service
    pv.send("POST", base + "/one", {}, b"1")
    next(iter(pv._IDLE.values()))[-1].kept_at -= 15
    pv.send("POST", base + "/two", {}, b"2")
    assert len(set(seen)) == 2


def test_a_connection_the_service_dropped_is_replaced_without_losing_the_request(service):
    base, seen, rules = service
    rules["drop"] = True
    assert pv.send("POST", base + "/one", {}, b"1")[0] == 200
    rules["drop"] = False
    status, data = pv.send("POST", base + "/two", {}, b"2")
    assert status == 200 and json.loads(data)["got"] == "2"
    assert len(set(seen)) == 2


def test_a_warmed_connection_is_the_one_the_first_request_uses(service):
    base, seen, _ = service
    assert pv.warm(base + "/anything") is True
    pv.send("POST", base + "/first", {}, b"")
    pv.send("POST", base + "/second", {}, b"")
    assert len(set(seen)) == 1
    assert pv.warm("http://127.0.0.1:1/x") is False


def test_a_streamed_answer_is_handed_over_as_it_arrives_and_redirects_are_not_followed(service):
    base, _, _ = service
    pieces = []
    status, data = pv.send("POST", base + "/s", {}, b"x", on_chunk=pieces.append)
    assert status == 200 and b"".join(pieces) == data
    status, data = pv.send("POST", base + "/moved", {}, b"key", on_chunk=pieces.append)
    assert status == 302 and json.loads(data)["path"] == "/moved"
    with pytest.raises(ValueError, match="https"):
        pv.send("POST", "http://api.elevenlabs.io/v1", {}, b"")


def test_the_page_gets_a_single_use_token_for_hearing_or_for_speaking():
    net = Net((200, dict(token="one-use-abc")), (200, dict(token="one-use-def")), (200, dict(token=EARS)))
    agent = desk(net, elevenlabs=EARS)
    assert agent.realtime(dict(kind="stt")) == dict(token="one-use-abc")
    assert agent.realtime(dict(kind="tts")) == dict(token="one-use-def")
    assert [c["url"].rsplit("/", 1)[1] for c in net.calls] == ["realtime_scribe", "tts_websocket"]
    with pytest.raises(pv.ProviderError):
        agent.realtime(dict(kind="tts"))          # never hand the key itself to the page
    with pytest.raises(ValueError, match="kind"):
        agent.realtime(dict(kind="llm"))


def test_a_call_opens_the_connections_its_replies_will_need(monkeypatch):
    opened = []
    monkeypatch.setattr(pv, "warm", lambda url: opened.append(url) or True)
    assert desk(Net(), elevenlabs=EARS, google=GOOGLE).warm(dict(provider="gemini")) == dict(opened=2)
    assert opened == [pv.ELEVENLABS, pv.Gemini.base]
    assert desk(Net()).warm(dict(provider="openai")) == dict(opened=0)
    with pytest.raises(ValueError, match="language model"):
        desk(Net()).warm(dict(provider="llama"))


def test_with_deltas_the_reply_reaches_the_page_piece_by_piece(monkeypatch):
    monkeypatch.setattr(pv.Client, "streaming", True)
    monkeypatch.setattr(pv.Gemini, "levels", {})
    monkeypatch.setattr(pv.Gemini, "unstreamed", set())

    def delta(text):
        return dict(event_type="step.delta", delta=dict(type="text", text=text))
    net = Net(sse(dict(event_type="step.delta", delta=dict(type="thought_summary", text="Hidden.")),
                  delta("Sure, "), delta("I can help."), delta(" What do you need?")))
    agent, rows = desk(net, google=GOOGLE), []
    final = agent.think(dict(turn=1, text="Hi", deltas=True), on_lead=rows.append)
    assert [r["delta"] for r in rows] == ["Sure, ", "I can help.", " What do you need?"]
    assert final["text"] == "Sure, I can help. What do you need?" and agent.turns[0]["agent"] == final["text"]


def playing_call(took_floor_at=None):
    """The agent talks for packets 1-20 and the caller talks over it from packet 8 to 30. The model reads the
    overlap as the agent's own voice, so only the page's words rule can stop the agent."""
    echo = dict(action="ignore", cue=dict(barge_in=0.05, backchannel=0.2, echo=0.95, action="ignore"),
                read_ms=500, onset_ms=256)
    engine = FakeEngine([Cue(end_of_turn=0.95, action="end_turn", reply_after_ms=0.0)] * 4,
                        Policy(end_of_turn_threshold=0.8, silence_slope=3.0, reply_timeout_ms=1500))
    session = cs.ConsoleSession(engine, FakeDetector([False] * 7 + [True] * 23, {24: echo}))
    events = []
    for i in range(1, 60):
        playing = i <= 20
        events += session.push(QUIET, QUIET, playing, took_floor=i == took_floor_at)[1]
    return events


def test_words_over_the_agent_open_the_callers_turn_when_the_page_stops_it():
    events = playing_call(took_floor_at=21)
    assert [e["reason"] for e in of(events, "overlap_read")] == ["the agent's own voice (echo)"]
    replies = of(events, "reply")
    assert len(replies) == 1 and replies[0]["turn"] == 1
    without = playing_call()
    assert not of(without, "reply"), "without the page's flag the speech over the agent is dropped"


def test_a_live_transcript_that_began_before_the_turn_is_accepted_and_its_lead_reported():
    engine = FakeEngine([Cue(end_of_turn=0.95, action="end_turn", reply_after_ms=0.0)] * 4)
    session = cs.ConsoleSession(engine, FakeDetector([False] * 40 + [True] * 20))
    events = []
    for _ in range(80):
        events += session.push(QUIET, QUIET, False)[1]
    turn = of(events, "reply")[0]["turn"]
    start, _ = session.turns[turn]
    end = session.commits[turn]
    pcm, lead = session.streamed_audio(turn, end)          # everything since the call began
    assert len(pcm) == 2 * end and lead == start
    assert session.streamed_audio(turn, 4 * cs.FRAME) == (pcm[-8 * cs.FRAME:], 0)      # inside the turn
    with pytest.raises(ValueError, match="inconsistent"):
        session.streamed_audio(turn, end + cs.FRAME)


def test_masks_found_in_the_lead_and_the_turn_are_applied_and_the_recording_starts_at_the_turn():
    pcm = np.full(32000, 1000, dtype="<i2").tobytes()      # two seconds: the turn is the second one
    heard = dict(words=[dict(text="call", start=1.1, end=1.3), dict(text="5551234", start=1.4, end=1.8)], entities=[])
    kept = privacy.review(pcm, heard, privacy.options(dict(mask=dict(padding_ms=0))), lead=16000)
    audio = np.frombuffer(base64.b64decode(kept["recording"]), dtype="<i2")
    assert len(audio) == 16000 and kept["text"] == "call [masked]"
    assert kept["masks"] == [dict(start=0.4, end=0.8, kind="mute")]
    assert (audio[:6400] == 1000).all() and not audio[6400:12800].any() and (audio[12800:] == 1000).all()
