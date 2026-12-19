"""Short-window reference suppression for the optional interruption read only."""
import numpy as np


def tail(x, size):
    a = x[-size:]
    return np.pad(a, (size-len(a),0)) if len(a)<size else a


def residual(mic, playback):
    """Align playback by phase correlation, attenuate its bands in the last second.

    The inputs end at the decision instant. Never use this output for transcription
    or the main encoder. Return the unchanged tail when alignment is uncertain.
    """
    x = tail(mic,16000)
    y = tail(playback,22400)
    if not np.any(x) or not np.any(y):
        return x
    cross = np.fft.rfft(y,32768)*np.conj(np.fft.rfft(x,32768))
    phase = np.fft.irfft(cross/(np.abs(cross)+1e-8))[:6401]
    lag = np.abs(phase).argmax()
    if abs(phase[lag]) < .055:
        return x
    ref = y[lag:lag+16000]
    win = np.hanning(401)[:-1]**.5
    def spec(a):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(a,200),400)[::200]
        return np.fft.rfft(frames*win)
    X, Y = spec(x), spec(ref)
    # Estimate the playback path from high-reference-energy frames.
    power = np.abs(Y)**2
    denom = power.sum(0)
    H = (X*Y.conj()).sum(0)/(denom+denom.max()*.0001+1e-10)
    err = X-Y*H
    estimate = power*(np.abs(H)**2)
    smooth = np.maximum(estimate,np.pad(estimate[:-1],((1,0),(0,0)))*.5)
    gain = np.abs(err)**2/(np.abs(err)**2+smooth*.8+1e-10)
    frames = np.fft.irfft(err*gain)*win
    return (frames[:-1,200:]+frames[1:,:200]).reshape(-1).astype("f")
