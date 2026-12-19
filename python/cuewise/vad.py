"""Low-latency microphone speech detection from the voice_activity output of Full."""
from __future__ import annotations

import numpy as np

from ._whisper_features import _HANN_WINDOW, _MEL_FILTERS, _power_spectrogram

HISTORY = 20480  # 1.28 seconds at 16 kHz
DILATIONS = (1, 1, 2, 4, 7, 1)


def weights(path):
    """Read the six fused convolutions once. Only the VAD tensors are retained."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(path), load_external_data=False).graph
    params = {v.name: v for v in graph.initializer}
    layers = []
    for i, d in enumerate(DILATIONS):
        w, b = [numpy_helper.to_array(params[f"speech.{k}{i}"]) for k in ("W","b")]
        size = 1 if i == 5 else 32
        if w.shape != (size, 80 if i == 0 else 32, 1 if i == 5 else 3) or b.shape != (size,):
            raise ValueError("unexpected VAD convolution")
        layers.append((w.transpose(2,1,0).reshape(-1,size).copy(), b.copy(), d))
    return tuple(layers)


def probability(layers, mel):
    """Run the last valid position of the same convolutions as the ONNX voice_activity output."""
    x = mel[:,-31:].T
    for w,b,d in layers[:-1]:
        width = len(x)-2*d
        x = np.concatenate((x[:width],x[d:d+width],x[2*d:]),axis=1) @ w + b
        x = x / (1 + np.exp(np.clip(-x,-80,80)))
    w,b,_ = layers[-1]
    return float(1 / (1+np.exp(np.clip(-(x @ w + b).item(),-80,80))))


def score(model, audio):
    if "voice_activity" not in model.skills:
        raise ValueError("model has no voice_activity output")
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("expected finite mono PCM")
    audio = audio[-HISTORY:]
    if not np.any(audio[-512:]):
        return 0.
    # The graph reads frames 699..798. Normalization uses recent audio only.
    # Include two extra frames of left history for the centered STFT.
    x = audio if len(audio) == HISTORY else np.pad(audio,(HISTORY-len(audio),0))
    x = (x - x.mean()) / max(.02, np.sqrt(x.var()+1e-7))
    power = _power_spectrogram(x[-34*160:], _HANN_WINDOW, 400, 160)
    mel = np.log10(np.maximum(_MEL_FILTERS.T @ power[:,2:-2], 1e-10))
    values = np.maximum(-.25, 1 + .25*np.maximum(mel, mel.max()-8)).astype(np.float32)
    value = probability(model._vad_weights, values)
    if not 0 <= value <= 1:
        raise ValueError("invalid voice activity")
    return value


def playback_match(mic: bytes, reference: bytes, *, room_guard: bool = False) -> bool:
    """Veto a delayed copy, optionally allowing attenuation and room distortion."""
    if not reference:
        return False
    if len(reference) != len(mic):
        raise ValueError("align the two channels")
    x = np.frombuffer(mic[-3072:], dtype="<i2").astype(float)
    r = np.frombuffer(reference[-15872:], dtype="<i2").astype(float)
    if len(x) < 256 or not np.any(r):
        return False
    # Before we have enough history a delayed copy begins with silence.
    # Keep all lags available even in the first packet of a new call.
    lag_window = len(x) + 6400
    if len(r) < lag_window:
        r = np.pad(r, (lag_window - len(r), 0))
    # Normalized cross-correlation over delays from 0 through 400 ms.
    x -= x.mean()
    energy = x @ x
    if energy < len(x) * 12**2:
        return False
    dot = np.fft.irfft(np.fft.rfft(r,8192) * np.fft.rfft(x,8192).conj(),8192)[:len(r)-len(x)+1]
    def sums(a):
        c = np.cumsum(np.r_[0.,a])
        return c[len(x):] - c[:-len(x)]
    power = sums(r*r) - sums(r)**2 / len(x)
    sim = dot / np.sqrt(energy*np.maximum(power,1.))
    k = int(np.argmax(sim))
    if sim[k] < (.78 if room_guard else .985) or power[k] <= 0:
        return False
    # A new voice in the latest packet invalidates even a strong older match.
    residual = x - (r[k:k+len(x)]-r[k:k+len(x)].mean()) * (dot[k]/power[k])
    tail = min(512,len(x))
    limit = .40 if room_guard else .04
    return bool(np.mean(residual[-tail:]**2) <= 12**2 + limit*np.mean(x[-tail:]**2))


class VoiceStream:
    """One detector per call. A quiet gap ends an activity segment, never a turn."""
    def __init__(self, model, *, room_guard: bool = False):
        if "voice_activity" not in model.skills:
            raise ValueError("model has no voice_activity output")
        if type(room_guard) is not bool:
            raise ValueError("room_guard must be a boolean")
        self.room_guard = room_guard
        self.model = model
        self.reset()

    def reset(self):
        self.history = b""
        self.reference = b""
        self.speaking = False
        self.samples = self.on = self.off = 0

    def push(self, pcm: bytes, agent_audio: bytes | None = None) -> dict:
        if not isinstance(pcm, bytes) or not 0 < len(pcm) <= 2048 or len(pcm)%2:
            raise ValueError("send 1 to 1024 samples of mono 16 kHz PCM16 per packet")
        if agent_audio is not None and (not isinstance(agent_audio, bytes) or len(agent_audio)!=len(pcm)):
            raise ValueError("supply a matching playback packet")
        history = (self.history + pcm)[-2*HISTORY:]
        ref = (self.reference + (agent_audio or bytes(len(pcm))))[-2*HISTORY:]
        mic = self.model.voice_activity(history)
        match = agent_audio is not None and mic >= .35 and playback_match(history, ref, room_guard=self.room_guard)
        p = 0. if match else mic
        self.history = history
        self.reference = ref
        n = len(pcm)//2
        self.samples += n
        self.on = self.on + n if p >= .5 else 0
        self.off = self.off + n if p < .35 else 0
        event = None
        if not self.speaking and self.on >= 1024:
            self.speaking, event = True, "speech_start"
        elif self.speaking and self.off >= 1536:
            self.speaking, event = False, "speech_end"
        return dict(probability=p, microphone_probability=mic, playback_match=match,
                    speaking=self.speaking, event=event, at_ms=self.samples/16,
                    silence_ms=self.off/16)
