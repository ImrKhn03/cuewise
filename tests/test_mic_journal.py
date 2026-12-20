"""The mic console keeps a record of each test call in its own file: the page's event record, how the call was set up,
and every request the console refused or failed."""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mic_console"))

import journal as jr  # noqa: E402
import server as console  # noqa: E402


def test_each_call_gets_its_own_file_and_the_console_adds_its_errors(tmp_path):
    room = console.Console(root=tmp_path, logs=tmp_path / "runs" / "mic-console")
    sid = "a" * 32
    path = room.journal.begin(sid, dict(model=dict(id="runs/x/cuewise-full.onnx"), config=dict(threads=4)))
    assert path.parent == tmp_path / "runs" / "mic-console" and path.name.endswith(f"-{sid[:8]}.jsonl")
    server = console.serve(0, room)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(where, payload):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{where}", data=json.dumps(payload).encode())
        request.add_header("Origin", f"http://localhost:{port}")
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, json.loads(answer.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    try:
        lines = [dict(type="read", t=1200, cue=dict(end_of_turn=0.91)), dict(type="you", t=1500, text="It is [masked], thanks")]
        assert ask(f"/api/log?sid={sid}", dict(entries=lines)) == (200, dict(written=2))
        assert ask(f"/api/log?sid={'b' * 32}", dict(entries=lines)) == (200, dict(written=0))     # an earlier call
        assert ask(f"/api/log?sid={sid}", dict(entries="no"))[0] == 400                        # not recorded itself
        assert ask(f"/api/log?sid={sid}", dict(entries=[{}] * 301))[0] == 400
        assert ask("/api/agent/keys", [])[0] == 400
        assert ask(f"/api/log?sid={sid}", dict(entries=[dict(type="big", text="x" * 70_000)])) == (200, dict(written=1))
    finally:
        server.shutdown()
        server.server_close()
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["type"] for line in saved] == ["session", "read", "you", "server_error", "big"]
    assert saved[0]["config"] == dict(threads=4) and saved[1]["cue"] == dict(end_of_turn=0.91)
    assert saved[3] == dict(type="server_error", path="/api/agent/keys", status=400,
                            error="send keys for elevenlabs, gemini, openai or vertex",
                            logged_at=saved[3]["logged_at"])
    assert saved[4]["note"] == "too large to keep" and "text" not in saved[4]


def test_a_full_file_stops_with_a_note_and_no_folder_means_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(jr, "LARGEST_FILE", 400)
    book = jr.Journal(tmp_path)
    path = book.begin("c" * 32, {})
    assert book.write([dict(type="x", text="y" * 300)], "c" * 32) == 0 and book.write([dict(type="z")]) == 0
    assert [json.loads(line)["type"] for line in path.read_text().splitlines()] == ["log_full"]
    quiet = jr.Journal(tmp_path / "quiet")
    assert not quiet.begin("e" * 32, {}).exists() and quiet.write([]) == 0 and not list((tmp_path / "quiet").iterdir())
    off = jr.Journal(None)
    assert off.begin("d" * 32, {}) is None and off.write([dict(type="x")]) == 0
