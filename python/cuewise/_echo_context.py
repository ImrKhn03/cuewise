"""Room-path stability over two seconds, independent of the short phase-delay estimate."""
import numpy as np
from ._intent import tail

_STEP = 160
_SIZE = 320
_WIN = np.sqrt(np.hanning(_SIZE + 1)[:-1]).astype("f")
_BANDS = np.array([2, 5, 9, 15, 23, 34, 50, 73, 106])
N = 32000
LAG = 6400


def _powers(a):
    frames = np.lib.stride_tricks.sliding_window_view(a, _SIZE)[::_STEP]
    p = np.abs(np.fft.rfft(frames * _WIN, axis=-1)) ** 2
    return np.add.reduceat(p, _BANDS, axis=-1)


def _similarity(x, y, axis=None):
    return np.sum(x*y, axis=axis) / np.sqrt(np.sum(x*x, axis=axis)*np.sum(y*y, axis=axis) + 1.e-10)


def _unit(x):
    s = x.sum(axis=-1, keepdims=True)
    return x / np.maximum(s, 1.e-10)


def _changes(x):
    return np.diff(x, axis=0)


def _summary(x):
    return np.mean(x), np.min(x), np.max(x), np.std(x), np.mean(x[-3:])


def evidence(microphone, playback):
    """Compare spectral transitions at a causal energy lag in the range 0 to 400 ms.

    A speakerphone can distort waveform phase or change delay. A separate alignment
    follows the syllable envelope. A brief room tail is allowed in each frequency band.
    """
    P = _powers(tail(microphone, N))
    Q = _powers(tail(playback, N + LAG))
    P = P / (P.mean() + 1.e-9)
    Q = Q / (Q.mean() + 1.e-9)
    raw = np.log1p(P * 50)
    far = np.log1p(Q * 50)
    # Use only aligned real audio in the scoring window. Left-hand history
    # before either channel starts has the same convention as the encoder.
    x, y = raw.sum(1)[-100:], far.sum(1)[-140:]
    slices = np.lib.stride_tricks.sliding_window_view(y, 100)
    cc = _similarity(x[None, :]-x.mean(), slices-slices.mean(1, keepdims=True), axis=1)
    idx = int(cc.argmax())
    Q = Q[idx:idx+len(P)]
    # Nonnegative short and long decays. All terms precede the current frame.
    pred = Q.copy()
    pred[1:] += .43*Q[:-1]
    pred[2:] += .25*Q[:-2]
    pred[3:] += .16*Q[:-3]
    pred[4:] += .08*Q[:-4]
    left = P[:-100]
    right = pred[:-100]
    ans = [cc[idx], cc.mean(), cc.std()]
    transfer = (left.sum(0)+1.)/(right.sum(0)+1.)
    answer = pred[-100:]
    current = P[-100:]
    prior = answer * transfer
    # A second estimate includes the current second and follows a gain change.
    estimate = answer * (current.sum(0)+1.)/(answer.sum(0)+1.)
    p, q, z = [np.log1p(w*50) for w in (current, estimate, prior)]
    a, b = current.sum(1), answer.sum(1)
    pa, pb = np.sqrt(a), np.sqrt(b)
    for X,Y in ((p,q),(p,z),(p,np.log1p(50*answer))):
        ans.extend((_similarity(X-X.mean(0),Y-Y.mean(0)), _similarity(_changes(X),_changes(Y)),
                    _similarity(X-X.mean(1,keepdims=True),Y-Y.mean(1,keepdims=True)),
                    _similarity(X[-25:],Y[-25:]), _similarity(X,Y)))
    ans.extend((_similarity(pa,pb), _similarity(pa-pa.mean(),pb-pb.mean()),
                _similarity(pa[-25:],pb[-25:]), _similarity(pa[:50],pb[:50]),
                _similarity(_changes(pa),_changes(pb)), _similarity(left.sum(0),current.sum(0)),
                _similarity(right.sum(0),answer.sum(0)), _similarity(transfer,(current.sum(0)+1.)/(answer.sum(0)+1.)),
                np.log1p(left.sum())-np.log1p(right.sum())-np.log1p(current.sum())+np.log1p(answer.sum())))
    # Twenty 50 ms blocks. Positive discrepancies mean unaccounted microphone power.
    def reduce(v):
        return v.reshape(20, 5, -1).mean(1)
    A, B, C = [reduce(v) for v in (current, estimate, prior)]
    w = np.sqrt(A.sum(1) / (A.sum(1).max() + 1.e-7))
    for err in (p-q,p-z):
        excess = reduce(np.maximum(err, 0.))
        ans.extend(_summary(np.sum(excess*_unit(A),1)*w))
        ans.extend(_summary(excess.max(1)*w))
    for v in (_similarity(np.sqrt(A),np.sqrt(B),1), _similarity(reduce(p),reduce(q),1),
              np.log1p(A.sum(1)*20)-np.log1p(B.sum(1)*20),
              np.log1p(A.sum(1)*20)-np.log1p(C.sum(1)*20)):
        ans.extend(_summary(v))
    return np.clip(np.asarray(ans, dtype="f"), -16., 16.)
