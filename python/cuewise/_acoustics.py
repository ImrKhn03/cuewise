"""Causal playback alignment and evidence of competing speech at 16 kHz.

A cue is evaluated on a 32 ms grid. This module reads the history ending at
the current packet, without looking at the caller onset or the next packet.
"""
from __future__ import annotations

import numpy as np

STEP = 512
DELAY = 6400
HISTORY = 16384
RING = HISTORY + DELAY
SILENT = 1e-10
_WINDOW = np.hanning(STEP + 1)[:-1].astype("f")
_BANDS = np.array([2, 5, 9, 14, 20, 28, 40, 56, 80, 112, 160, 216])


def _align(x, y):
    """PHAT, including a small floor to down-weight silent frequency bands."""
    x, y = x[-4096:], y[-(4096+DELAY):]
    cross = np.fft.rfft(y, 16384) * np.fft.rfft(x, 16384).conj()
    power = np.abs(cross)
    phase = np.fft.irfft(cross / (power + power.mean() * .0001 + 1e-9))
    plausible = np.abs(phase[:DELAY+1])
    index = int(plausible.argmax())
    return DELAY - index, float(plausible[index])


def _spec(x):
    return np.fft.rfft(x.reshape(-1, STEP)*_WINDOW, axis=1)


def _band_sum(a):
    return np.add.reduceat(a, _BANDS, axis=1)


def _cosine(a, b):
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-16))


def _ratio(a, b):
    return np.log10(a + 1e-8) - np.log10(b + 1e-8)


def _relation(X, Y, peak, track):
    """Compare the last 96 ms with the preceding room response."""
    P, Q = np.abs(X)**2, np.abs(Y)**2
    cross = X * Y.conj()
    p, q = _band_sum(P), _band_sum(Q)
    a, b = p.sum(1), q.sum(1)
    recent = slice(-3, None)
    past = slice(None, -3)
    pa, pb = a[recent].sum(), b[recent].sum()
    ra, rb = a[past].sum(), b[past].sum()
    gain = _ratio(ra, rb)
    # An extra frame allows for reverberation after the direct path.
    smear = q + .35*np.roll(q, 1, axis=0) + .12*np.roll(q, 2, axis=0)
    smear[:2] = q[:2]
    past_p, past_q = p[past].sum(0), smear[past].sum(0)
    recent_p, recent_q = p[recent].sum(0), smear[recent].sum(0)
    expectation = recent_q * (past_p + .002*ra) / (past_q + .002*rb + SILENT)
    pred = _ratio(recent_p + .0005*pa, expectation + .0005*ra)
    logp, logq = np.log10(a + 1e-6), np.log10(b + 1e-6)

    def similarity(start):
        s = slice(start, None)
        z = cross[s].sum(0)
        total = P[s].sum()*Q[s].sum()
        return [abs(z.real.sum()) / np.sqrt(total + 1e-12),
                np.abs(z).sum() / np.sqrt(total + 1e-12),
                _cosine(np.sqrt(p[s].sum(0)), np.sqrt(q[s].sum(0)))]

    # Least-squares gain inferred only from older reference-containing frames.
    denom = Q[past].sum(0)
    H = cross[past].sum(0) / (denom + denom.max()*.0003 + SILENT)
    estimate = Y[recent] * H
    residual = np.abs(X[recent]-estimate)**2
    error = residual.sum()
    expected = (np.abs(estimate)**2).sum()
    excess = _ratio(pa, pb) - gain
    e_now = _ratio(a[-1], b[-1]) - gain
    floor = np.log10(pa+1e-9)
    weighted = np.sum(pred*recent_p)/(pa+1e-8)
    temporal = _cosine(logp-logp.mean(), logq-logq.mean())
    raw = [peak, track, *similarity(-2), *similarity(-6), *similarity(-20),
           temporal, _cosine(np.sqrt(a[-12:]),np.sqrt(b[-12:])),
           _cosine(np.sqrt(recent_p),np.sqrt(expectation)), pred.mean(), pred.max(),
           pred.min(), pred.std(), weighted, excess, abs(excess), e_now, abs(e_now),
           _ratio(pa,ra),_ratio(pb,rb),_ratio(error,pa),_ratio(error,expected),
           floor,np.log10(pb+1e-9),_ratio(pa,pb),_ratio(pa,a.max()),
           _ratio(pb,b.max()),_ratio(ra,rb)]
    return np.clip(np.asarray(raw, dtype="f"), -6., 6.)


class Room:
    """Track a changing loudspeaker delay without trusting a noisy new peak."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.lag = self.n = 0
        self.peak = self.track = 0.

    def observe(self, mic: bytes, ref: bytes):
        """One update per 512 samples. Histories can include leading zero padding."""
        def tail(buf, size):
            y = np.frombuffer(buf[-2*size:],dtype="<i2").astype("f") / 32768.
            return y if len(y)==size else np.pad(y, (size-len(y),0))
        x, y = tail(mic,HISTORY), tail(ref,RING)
        if self.n % 3 == 0 or self.track < .045:
            lag, self.peak = _align(x,y)
            if self.peak >= self.track or (self.peak > .05 and abs(lag-self.lag) <= 24):
                self.lag = lag
                self.track = self.peak
        self.n += 1
        self.track *= .955
        aligned = y[DELAY-self.lag:RING-self.lag]
        return _relation(_spec(x), _spec(aligned), self.peak, self.track)
