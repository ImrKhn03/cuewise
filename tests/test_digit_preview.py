"""No network, microphone, or stored recordings."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest

from cuewise.privacy import BLOCK, SIZE, DigitPreview


class Net:
    def __init__(self,score=.05):
        self.score = score

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={"cuewise.masked_pcm":"digit_preview_240_v1",
                                                     "cuewise.digit_threshold":".62"})

    def run(self,outputs,data):
        raw = data["privacy_pcm"]
        return np.full((1,30,1),self.score,"f"),raw


def stream(score=.05):
    return DigitPreview(SimpleNamespace(_session=Net(score)))


def test_release_with_lookahead_and_mute_queued_tail():
    s = stream()
    block = np.arange(BLOCK,dtype="<i2").tobytes()
    assert s.push(block)==b""
    assert s.push(block[0:-2])==b""
    assert s.push(block[-2:])==block
    assert s.finish()==bytes(SIZE)
    with pytest.raises(RuntimeError):
        s.push(block)


def test_protection_stays_with_input_across_blocks_even_if_next_push_is_clear():
    s = stream()
    pcm = b"zz"*(BLOCK*3)
    assert not s.push(pcm[:SIZE-16])
    assert not s.push(pcm[SIZE-16:SIZE+32],force_mute=True)
    out = s.push(pcm[SIZE+32:])
    assert out==pcm[:SIZE-16]+bytes(48)+pcm[SIZE+32:SIZE*2]
    assert s.finish()==bytes(SIZE)


def test_invalid_output_or_packet_ends_the_call():
    s = stream(np.nan)
    with pytest.raises(ValueError):
        s.push(b"z"*(SIZE*2))
    with pytest.raises(RuntimeError):
        s.finish()
    assert not s._history and not s._pending
    for invalid in (b"", b"x", bytes(256002)):
        s = stream()
        with pytest.raises(ValueError):
            s.push(invalid)
        with pytest.raises(RuntimeError):
            s.push(b"zz")


def test_rejects_models_without_digit_output():
    with pytest.raises(ValueError,match="experimental digit filter"):
        DigitPreview(SimpleNamespace(_session=SimpleNamespace(get_modelmeta=lambda:SimpleNamespace(
            custom_metadata_map={}))))


def test_private_turn_protects_queued_samples_and_stays_muted_across_unmute():
    s = stream()
    data = b"kk"*BLOCK
    assert s.push(data[:48])==b""
    s.set_private(True)
    assert s.push(data+data[:40])==b""
    assert not any(s._pending)
    s.set_private(False)
    assert s.push(data*2)==bytes(SIZE+88)+data[88:]
    assert s.push(data)==data
    assert s.finish()==bytes(SIZE+88)
    with pytest.raises(RuntimeError):
        s.set_private(False)


def test_private_turn_skips_inference_and_invalid_control_discards_input():
    s = stream(np.nan)
    s.set_private(True)
    assert s.push(b"yy"*BLOCK*3)==bytes(SIZE*2)
    with pytest.raises(ValueError):
        s.set_private("off")
    with pytest.raises(RuntimeError):
        s.push(b"xx")
    assert not s._pending and not s._history


def test_another_calls_private_switch_cannot_mute_this_stream():
    private, ordinary = stream(), stream()
    private.set_private(True)
    pcm = b"xx"*BLOCK
    assert private.push(pcm*2)==bytes(SIZE)
    assert ordinary.push(pcm*2)==pcm
    private.close()
    assert ordinary.push(pcm)==pcm
    ordinary.close()


def test_mute_when_worker_incorrectly_returns_original_audio_with_high_risk():
    s = stream(.9)
    assert s.push(b"z"*(SIZE*3))==bytes(2*SIZE)
    s.close()
    with pytest.raises(RuntimeError):
        s.finish()


MODELS = [Path("runs/full-v098")/directory/"cuewise-full.onnx"
          for directory in ("digit-experiment/filtered","digit-context")]


@pytest.mark.parametrize("model",MODELS)
def test_onnx_pcm_is_packet_invariant_and_one_model_retains_turn_features(model):
    if not model.exists():
        pytest.skip("local development model unavailable")
    import onnxruntime as ort
    from cuewise import Cuewise
    ort.set_default_logger_severity(3)
    engine = Cuewise.load(model,threads=2)
    pcm = np.random.default_rng(7).integers(-500,500,BLOCK*4+22,dtype="<i2").tobytes()
    def run(n):
        s = DigitPreview(engine)
        return b"".join(s.push(pcm[i:i+n]) for i in range(0,len(pcm),n))+s.finish()
    assert run(len(pcm))==run(1024)
    assert len(engine.languages)==48
    assert 0<=engine.predict(pcm).end_of_turn<=1
