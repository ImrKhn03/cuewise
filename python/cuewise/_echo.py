"""Causal acoustic evidence for the optional full-resolution playback input."""
from __future__ import annotations

import numpy as np
from ._intent import tail

N = 16000
LAG = 6400
SIZE = 400
WINDOW = np.sqrt(np.hanning(SIZE+1)[:-1]).astype("f")
BINS = np.array([2,4,8,13,20,29,42,58,80,108,142,180])


def _cos(a, b, axis):
    return (a*b).sum(axis) / np.sqrt((a*a).sum(axis)*(b*b).sum(axis) + 1e-16)


def _spectrum(a):
    frames = np.lib.stride_tricks.sliding_window_view(a, SIZE)[::200]
    return np.fft.rfft(frames*WINDOW)


def _bands(x):
    return np.add.reduceat(x, BINS, axis=1)


def _temporal(a):
    return (a-a.mean(axis=0,keepdims=True)).ravel()


def _summaries(z):
    return z.mean(), z.std(), z.min(), z.max(), z[-16:].mean()


def evidence(microphone, playback):
    """Analyze one second against 0–400 ms of past playback delay.

    The highest phase-correlation peak chooses the delay. Coherence, spectral
    transfer error and energy changes distinguish room reflections from another
    voice. Neither raw channel nor transcription audio is modified.
    """
    x = tail(microphone,N)
    y = tail(playback,N+LAG)
    cross = np.fft.rfft(y,32768) * np.fft.rfft(x,32768).conj()
    phase = np.abs(np.fft.irfft(cross/(np.abs(cross)+1e-8))[:LAG+1])
    lag = int(phase.argmax())
    ref = y[lag:lag+N]
    peak = float(phase[lag])
    # Normalize independently so absolute gain cannot decide the classification.
    a, b = np.mean(x*x), np.mean(ref*ref)
    X = _spectrum(x/np.sqrt(a+1e-10))
    Y = _spectrum(ref/np.sqrt(b+1e-10))
    P,Q = np.abs(X)**2,np.abs(Y)**2
    Z = X*Y.conj()
    p, q = _bands(P),_bands(Q)
    left,right = p.sum(0),q.sum(0)
    pa,pb = p.sum(1),q.sum(1)
    scale = np.sqrt(np.sum(P)*np.sum(Q)+1e-12)
    # Account for decay after an energetic frame.
    smooth = q.copy()
    smooth[1:] += .45*q[:-1]
    smooth[2:] += .18*q[:-2]
    smooth[3:] += .08*q[:-3]
    predicted = smooth * (left+1.) / (smooth.sum(0)+1.)
    logp,logq = np.log1p(p),np.log1p(q)
    ratio = np.log1p(p)-np.log1p(predicted)
    weight = np.sqrt(pa/(pa.max()+1e-6))
    excess = (p*np.clip(ratio,0.,12.)).sum(1)/(pa+10.)
    H = Z.sum(0)/(Q.sum(0)+.0001*Q.sum(0).max()+1e-6)
    dist = np.abs(X-Y*H)**2
    pred = np.abs(Y*H)**2
    err = dist.sum(1)/(P.sum(1)+5.)
    # Independently estimate each half of the room response.
    mid = len(P)//2
    A = Z[:mid].sum(0)/(Q[:mid].sum(0)+20.)
    B = Z[mid:].sum(0)/(Q[mid:].sum(0)+20.)
    density = (a+1e-12)/(b+1e-12)
    v = [peak,peak/np.sqrt(np.mean(phase*phase)+1e-9)*.01,
         np.sqrt(np.sum(phase[max(lag-240,0):min(lag+241,len(phase))]**2)),
         abs(Z.real.sum())/scale,np.abs(Z.sum(0)).sum()/scale,
         _cos(np.sqrt(pa),np.sqrt(pb),0),_cos(np.sqrt(left),np.sqrt(right),0),
         _cos(np.sqrt(pa),np.sqrt(predicted.sum(1)),0),
         _cos(np.sqrt(p),np.sqrt(predicted),None),_cos(np.sqrt(p),np.sqrt(q),None),
         _cos(_temporal(logp),_temporal(logq),0),
         _cos(_temporal(logp),_temporal(np.log1p(smooth)),0),
         _cos(_temporal(np.log1p(pa)),_temporal(np.log1p(pb)),0),
         _cos(_temporal(np.sqrt(p)),_temporal(np.sqrt(q)),0),
         _cos(A.real,B.real,0),_cos(A.imag,B.imag,0),
         dist.sum()/(P.sum()+1.),pred.sum()/(P.sum()+1.),
         np.log10(a+1e-12),np.log10(b+1e-12),np.log10(density)]
    for signal in (excess*weight,err*weight,np.abs(Z.real.sum(1))/np.sqrt((P.sum(1)+1.)*(Q.sum(1)+1.)),
                   _cos(np.sqrt(p),np.sqrt(q),1),_cos(np.sqrt(p),np.sqrt(predicted),1),
                   np.log1p(pa)-np.log1p(pb),np.log1p(pa),np.log1p(pb),
                   np.log1p(dist.sum(1))-np.log1p(pred.sum(1))):
        v.extend(_summaries(signal))
    return np.clip(np.asarray(v,dtype="f"),-16.,16.)
