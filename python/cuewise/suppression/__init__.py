"""Streaming spectral suppression for the experimental Full graph. One filter per call."""
from __future__ import annotations

import json
import numpy as np

HOP, SIZE, PACKET = 128, 256, 512
WINDOW = np.sin(np.pi*(np.arange(SIZE)+.5)/SIZE).astype("f")
LAYOUT = "spectral_gain_16k_v1"
BASIS = (.6,2.,8.,32.)


def features(power,floor):
    ratio = power/(floor+1e-9)
    local = ratio/(ratio+2.)
    frame = local.mean(1,keepdims=True)
    nearby = local.copy()
    nearby[:,1:] += .5*local[:,:-1]
    nearby[:,:-1] += .5*local[:,1:]
    nearby[:,1:-1] /= 2.
    nearby[:,[0,-1]] /= 1.5
    energy = power.mean(1,keepdims=True)
    broadband = energy/(energy+6*floor.mean(axis=-1,keepdims=True)+1e-9)
    return np.stack([*(ratio/(ratio+c) for c in BASIS),nearby,
                     np.broadcast_to(frame,local.shape),local*frame,
                     np.broadcast_to(broadband,local.shape),local*broadband],axis=-1)


class Spectrum:
    """Analyze consecutive 32 ms packets and track the background power per frequency."""
    def __init__(self):
        self.prev = np.zeros(HOP,"f")
        self.smooth = None
        self.history = []

    def step(self, pcm):
        if pcm.shape!=(PACKET,) or not np.isfinite(pcm).all():
            raise ValueError("expected 512 finite samples")
        frames = np.lib.stride_tricks.sliding_window_view(np.r_[self.prev,pcm],SIZE)[::HOP]
        self.prev = pcm[-HOP:].copy()
        spec = np.fft.rfft(frames*WINDOW)
        power = (abs(spec)**2).astype("f")
        avg = power.mean(0)
        self.smooth = avg if self.smooth is None else .6*self.smooth+.4*avg
        self.history.append(self.smooth)
        if len(self.history)>40:
            self.history.pop(0)
        # A lower quantile resists short utterances. Ease into the estimate
        # so an immediate greeting is not treated as a full noise profile.
        i = len(self.history)//6
        floor = np.partition(self.history,i,axis=0)[i]*min(len(self.history)/16,1.)*1.25
        return spec,power,np.maximum(floor,1e-9).astype("f")


class NoiseSuppression:
    """PCM16 mono at 16 kHz. Each packet returns 512 samples delayed by 128.
    Send the aligned reference to the overlap detector. finish() drains the tail.
    """
    def __init__(self, engine):
        meta = engine._session.get_modelmeta().custom_metadata_map
        if meta.get("cuewise.suppression")!=LAYOUT:
            raise ValueError("this model has no suppression weights")
        # As with the live VAD, load the small projection once. Fetching
        # just noise_gain can still run the entire eight-second encoder.
        self.weights = np.asarray(json.loads(meta["cuewise.noise_weights"]),dtype="f")
        if self.weights.shape!=(10,) or not np.isfinite(self.weights).all():
            raise ValueError("invalid suppression projection")
        self.reset()

    def reset(self):
        self.spectrum = Spectrum()
        self.tail = np.zeros(HOP,"f")
        self.ref = bytes(2*HOP)
        self.closed = False
        self.started = False

    def push(self,mic: bytes,ref: bytes=bytes(2*PACKET)):
        if self.closed:
            raise RuntimeError("stream finished")
        if any(not isinstance(p,bytes) or len(p)!=2*PACKET for p in (mic,ref)):
            raise ValueError("expected two 32 ms PCM16 packets")
        x = np.frombuffer(mic,"<i2").astype("f")/32768.
        spec,power,floor = self.spectrum.step(x)
        gains = np.clip(features(power,floor)@self.weights[:-1]+self.weights[-1],.12,1.)
        if gains.shape!=power.shape or not np.isfinite(gains).all() or gains.min()<0 or gains.max()>1:
            raise ValueError("invalid suppression gains")
        frames = np.fft.irfft(spec*gains)*WINDOW
        out = frames[:,:HOP].copy()
        out[0] += self.tail
        out[1:] += frames[:-1,HOP:]
        if not self.started:
            out[0] = 0
            self.started = True
        self.tail = frames[-1,HOP:].copy()
        pcm = np.clip(np.rint(out*32768),-32768,32767).astype("<i2").tobytes()
        aligned = self.ref+ref[:-2*HOP]
        self.ref = ref[-2*HOP:]
        return pcm,aligned

    def finish(self):
        if self.closed:
            raise RuntimeError("stream finished")
        result = b""
        if self.started:
            result = self.push(bytes(2*PACKET))[0][:2*HOP]
        self.reset()
        self.closed = True
        return result
