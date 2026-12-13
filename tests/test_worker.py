import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cuewise.worker import serve

STAND_IN = Path(os.environ.get("CUEWISE_STAND_IN", Path.home() / ".cache" / "cuewise" / "smart-turn-v3.2.onnx"))
pytestmark = pytest.mark.skipif(not STAND_IN.exists(), reason="stand-in model not cached")


def test_worker_announces_ready_answers_requests_and_rejects_bad_input():
    pcm = (np.sin(np.arange(16000) / 16000 * 2 * np.pi * 200) * 6000).astype("<i2").tobytes()
    requests = [json.dumps({"audio": base64.b64encode(pcm).decode(), "agent_audio": base64.b64encode(pcm).decode()}),
                json.dumps({"audio": "not base64!"}),
                json.dumps({"audio": base64.b64encode(b"\x00" * (16000 * 2 * 9)).decode()}),  # 9 s: too long
                "not json"]
    out = io.StringIO()
    serve(str(STAND_IN), io.StringIO("\n".join(requests) + "\n"), out)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["ready"] and lines[0]["model"] == "smart-turn-v3.2" and lines[0]["heads"] == ["end_of_turn"]
    assert lines[0]["hears_agent"] is False              # agent audio sent to a model that does not use it is ignored
    assert 0.0 <= lines[1]["probability"] <= 1.0 and lines[1]["action"] in ("end_turn", "wait")
    assert lines[2:] == [{"error": True}] * 3


def test_worker_takes_the_length_of_the_silence(tmp_path, monkeypatch):
    policy = tmp_path / "cuewise.toml"
    policy.write_text("[cuewise]\nend_of_turn_threshold = 1.0\nsilence_slope = 100.0\n")  # any score: at most 277 ms
    monkeypatch.setenv("CUEWISE_POLICY", str(policy))
    audio = base64.b64encode((np.sin(np.arange(16000) / 16000 * 2 * np.pi * 200) * 6000).astype("<i2").tobytes()).decode()
    requests = [json.dumps({"audio": audio}), json.dumps({"audio": audio, "silence_ms": 300}),
                json.dumps({"audio": audio, "silence_ms": -5}), json.dumps({"audio": audio, "silence_ms": "long"})]
    out = io.StringIO()
    serve(str(STAND_IN), io.StringIO("\n".join(requests) + "\n"), out)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[1]["action"] == "wait" and 0 < lines[1]["cue"]["reply_after_ms"] <= 277
    assert lines[2]["action"] == "end_turn"
    assert lines[3:] == [{"error": True}] * 2
