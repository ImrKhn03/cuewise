"""Room filter checks, local only: the console's preview registry and the filter's own clock. The Pipecat side is in
test_pipecat_turns.py."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"examples"/"mic_console"))
import server
from cuewise import Cuewise
from cuewise.suppression import NoiseSuppression

MODEL = "runs/full-v098/room-filter/cuewise-full.onnx"
pytestmark = pytest.mark.skipif(not (ROOT/MODEL).exists(),reason="experimental model unavailable")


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
