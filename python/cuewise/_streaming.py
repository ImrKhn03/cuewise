"""Shared packet clock and acoustic evidence for Cuewise Full live playback."""
from __future__ import annotations
from collections import deque
import numpy as np

FRAME = 512
TAIL = 32
WIDTH = 33
READS = (500, 800)


def weights(path):
    """The packet classifier uses the same tensors as the live ONNX branch."""
    from onnx import load, numpy_helper
    graph = load(str(path), load_external_data=False).graph
    params = {v.name: v for v in graph.initializer}
    result = {}
    for name, dim in (("center", 1), ("inverse", 1), ("linear", 1), ("absolute", 1), ("cross", 2), ("bias", 0)):
        value = numpy_helper.to_array(params["room." + name]).copy()
        if value.shape != (WIDTH,) * dim or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("invalid acoustic weights")
        result[name] = value
    return result


def score(features, params):
    z = np.clip((features - params["center"]) * params["inverse"], -3, 3)
    raw = (z @ params["cross"]) @ z + z @ params["linear"] + np.abs(z) @ params["absolute"] + params["bias"]
    return float(np.clip(raw, 0., 1.))


class Clock:
    """A per-call onset detector. A VAD start only schedules decisions."""
    def __init__(self, reads=READS):
        if reads not in ((500,), (800,), READS):
            raise ValueError("expected a 500 ms read, an 800 ms read, or both")
        self.reads = reads
        self.samples = 0
        self.reset()

    def reset(self):
        self.speaking = False
        self.on = self.off = 0
        self.origin = self.samples
        self.last = self.samples - 16000
        self.pending = deque()
        self.evidence = deque(maxlen=TAIL + 2)
        self.interrupted = False

    def advance(self, mic, near, *, active, observation=None):
        self.samples += FRAME
        if observation is not None:
            self.evidence.append((self.samples, observation))
        # Independent onset and release thresholds prevent a noisy frame
        # from ending an otherwise continuous utterance.
        veto = near < (.42 if self.speaking else .65)
        p = 0. if veto else mic
        self.on = self.on + FRAME if p >= .5 else 0
        self.off = self.off + FRAME if p < .35 else 0
        event = None
        if not self.speaking and self.on >= 2*FRAME:
            self.speaking, event = True, "speech_start"
            start = self.samples - 2*FRAME
            if active and not self.interrupted and start - self.last >= 10*FRAME:
                self.last = start
                for ms in self.reads:
                    self.pending.append((start + ms*16, start, ms))
        elif self.speaking and self.off >= 3*FRAME:
            self.speaking, event = False, "speech_end"
        due = None
        if self.pending and self.pending[0][0] <= self.samples:
            due = self.pending.popleft()
        return dict(probability=p, microphone_probability=mic, caller_score=near,
                    playback_match=veto and mic >= .35, speaking=self.speaking, event=event,
                    at_ms=self.samples/16, silence_ms=self.off/16), due

    def history(self, end):
        """Exclude the partial packet crossing the exact read deadline."""
        values = [v for t,v in self.evidence if t <= end][-TAIL:]
        result = np.zeros((TAIL, WIDTH+1), np.float32)
        if values:
            result[-len(values):] = values
        return result

    def stop(self):
        self.interrupted = True
        self.pending.clear()
