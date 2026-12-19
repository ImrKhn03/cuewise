import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cuewise.worker import pcm_frames, serve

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


def test_parallel_worker_keeps_order_even_for_errors(monkeypatch):
    monkeypatch.setenv("CUEWISE_PARALLEL", "2")
    one = base64.b64encode(b"\1\0" * 16000).decode()
    jobs = [json.dumps({"audio": one, "silence_ms": 1500}), "null", "bad", json.dumps({"audio": one})]
    out = io.StringIO()
    serve(str(STAND_IN), io.StringIO("\n".join(jobs)), out)
    lines = list(map(json.loads, out.getvalue().splitlines()))
    assert lines[0]["parallel"] == 2
    assert len(lines) == 5 and lines[1]["probability"] == lines[4]["probability"]
    assert lines[2:4] == [{"error": True}, {"error": True}]


def test_binary_audio_roundtrip_and_legacy_predictions(monkeypatch):
    monkeypatch.setenv("CUEWISE_PARALLEL", "2")
    samples = [((b"\n\xff\x00\x01" * 64000), b"\xff\n" * 128000), (b"\xff\x00" * 121, b"")]
    frames, legacy = [], []
    for mic, ref in samples:
        header = dict(mic_bytes=len(mic), agent_bytes=len(ref), silence_ms=200)
        frames.append(json.dumps(header).encode() + b"\n" + mic + ref)
        legacy.append(json.dumps(dict(audio=base64.b64encode(mic).decode(),
                                      agent_audio=base64.b64encode(ref).decode(), silence_ms=200)))
    decoded = list(pcm_frames(io.BytesIO(b"".join(frames))))
    assert [(m, r or b"") for _, m, r in decoded] == samples

    def outputs(lines):
        out = io.StringIO()
        serve(str(STAND_IN), lines, out)
        rows = list(map(json.loads, out.getvalue().splitlines()))[1:]
        assert len(rows) == len(samples)
        for row in rows:
            row.pop("inference_ms")
            row["cue"].pop("inference_ms", None)
        return rows

    assert outputs(decoded) == outputs(legacy)


@pytest.mark.parametrize("mic,ref", [(1, 0), (2, 3), (0, 2), (-2, 0), (2, -2), (256002, 0),
                                      (2, 256002), (False, 0), ("2", 2), (2, 0.0)])
def test_binary_frame_rejects_invalid_sizes(mic, ref):
    buf = json.dumps(dict(mic_bytes=mic, agent_bytes=ref)).encode() + b"\n"
    with pytest.raises(ValueError, match="channel size"):
        list(pcm_frames(io.BytesIO(buf)))


@pytest.mark.parametrize("frame", [b"{}", b"[]\n", b"{}\n", b"x" * 4096 + b"\n",
                                   b'{"mic_bytes":2,"agent_bytes":2}\n123'])
def test_binary_frame_rejects_broken_stream(frame):
    with pytest.raises(ValueError):
        list(pcm_frames(io.BytesIO(frame)))
