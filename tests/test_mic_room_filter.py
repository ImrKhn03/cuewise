"""Room filter checks, local only. No listening device or provider access."""
import base64
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"examples"/"mic_console"))
import server
import console_session as cs
from cuewise import Cuewise
from cuewise.suppression import NoiseSuppression

MODEL = "runs/full-v098/room-filter/cuewise-full.onnx"
pytestmark = pytest.mark.skipif(not (ROOT/MODEL).exists(),reason="experimental model unavailable")


def test_room_veto_preserves_late_read_and_does_not_open_a_turn():
    stream = Cuewise.load(ROOT/MODEL).live()
    detector = cs.LiveDetector(stream)
    session = cs.ConsoleSession(stream.model, detector)
    clock = stream.clock
    for i in range(16):
        _, due = clock.advance(1., 1., active=True)
    assert due[-1]==500
    clock.veto = True
    clock.stop()
    event = dict(action="interrupt", cue=dict(echo=0.), read_ms=500, onset_ms=0.)
    read, = session._overlap(event,512,True)
    assert read["action"]=="ignore" and not session.interrupted and session.turn_from is None
    for i in range(9):
        _, due = clock.advance(1.,1.,active=True)
    assert due[-1]==800
    clock.veto = False
    clock.stop()
    assert clock.interrupted
    assert session._overlap(dict(event,read_ms=800),800)[-1]["type"]=="interrupt"


def test_model_previews_are_checked_without_replacing_an_active_call(tmp_path):
    path = tmp_path/MODEL
    path.parent.mkdir(parents=True)
    path.write_bytes(b"wrong file")
    registry = tmp_path/"examples/mic_console/previews.json"
    registry.parent.mkdir(parents=True)
    app = server.Console(root=tmp_path,cache=tmp_path/"empty")
    assert not app.models()
    registry.write_text(json.dumps({"room-filter": {"label":"Trial", "sha256":"a"*64}}))
    assert app.models()[0].id==MODEL
    with pytest.raises(ValueError,match="measured build"):
        app.open(dict(model=MODEL),preview=True)
    registry.write_text(json.dumps({"../outside": {"label":"Trial", "sha256":"a"*64}}))
    with pytest.raises(ValueError,match="preview entry"):
        app.models()


def test_clock_and_reset():
    engine = Cuewise.load(ROOT/MODEL)
    filt = NoiseSuppression(engine)
    rng = np.random.default_rng(999)
    pairs = [tuple(rng.integers(-500,500,512).astype("<i2").tobytes() for _ in range(2)) for _ in range(8)]
    before = [filt.push(x,y) for x,y in pairs]
    refs = b"".join(y for _,y in before)
    assert refs==bytes(256)+b"".join(y for _,y in pairs)[:-256]
    assert before[0][0][:256]==bytes(256)
    assert len(filt.finish())==256
    with pytest.raises(RuntimeError):
        filt.push(*pairs[0])
    filt.reset()
    assert [filt.push(x,y) for x,y in pairs]==before
    filt.reset()
    assert filt.finish()==b""


def test_filtered_mic_matches_batch_and_stream_but_detector_keeps_raw(tmp_path):
    server_app = server.Console(root=ROOT,logs=tmp_path)
    assert server_app.models()[0].id!=MODEL
    config = dict(model=MODEL,threads=2)
    sid = server_app.open(dict(**config,agent=True))["sid"]
    session = server_app.sessions[sid]
    x = np.random.default_rng(10).integers(-250,250,4096).astype("<i2").tobytes()
    records = b"".join(b"\x00"+x[i:i+1024]+bytes(1024) for i in range(0,len(x),1024))
    result = server_app.audio(sid,records)
    y = base64.b64decode(result["filtered"])
    assert len(result["frames"])==8
    assert len(y)==len(x) and y!=x
    assert session.tape==y and session.mic==x
    assert server_app.close(sid)["closed"]
    observe = server_app.open(config)["sid"]
    assert "filtered" not in server_app.audio(observe,records)
    assert not server_app.sessions[observe].tape
