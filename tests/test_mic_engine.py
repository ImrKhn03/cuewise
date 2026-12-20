"""The mic console's HTTPS plumbing for the account lists: connections kept open between requests, a dropped one
replaced, and a redirect never followed with a key."""
import http.client
import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mic_console"))

import providers as pv  # noqa: E402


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


def test_a_redirect_is_answered_as_it_is_and_never_followed(service):
    base, _, _ = service
    status, data = pv.send("POST", base + "/moved", {}, b"key")
    assert status == 302 and json.loads(data)["path"] == "/moved"
    with pytest.raises(ValueError, match="https"):
        pv.send("POST", "http://api.elevenlabs.io/v1", {}, b"")
