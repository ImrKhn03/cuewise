"""Experimental local spoken-digit filtering for synthetic audio only.

This is not a PII detector. Other sensitive speech and some digits will pass.
One stream per caller. Never fall back to sending raw PCM after an error.
"""
from __future__ import annotations
import numpy as np
from .. import runtime

BLOCK = 3840                 # 240 ms at 16 kHz
SIZE = 2 * BLOCK             # PCM16 bytes
_LAYOUTS = {"digit_preview_240_v1": (BLOCK, (1,30,1)),
            "digit_preview_160_v2": (2560, (1,1))}


class DigitPreview:
    """Use an existing Cuewise engine. push() returns only processed PCM16.

    The graph sees one future block. Unresolved samples are silenced on
    finish() and discarded on close(). force_mute=True protects a known
    sensitive packet independently of the experimental classifier. Call
    set_private(True) before asking for private information. Keep it on
    until the entire answer, including corrections, has ended.
    """

    def __init__(self, engine):
        self._net = engine._session
        meta = self._net.get_modelmeta().custom_metadata_map
        layout = _LAYOUTS.get(meta.get("cuewise.masked_pcm"))
        if layout is None:
            raise ValueError("requires a Full model with the experimental digit filter")
        self.block_samples, self._score_shape = layout
        self.block_bytes = 2 * self.block_samples
        self._history_limit = 2 * (runtime.WINDOW - 2 * self.block_samples)
        self._threshold = np.float32(meta["cuewise.digit_threshold"])
        if not 0 < self._threshold < 1:
            raise ValueError("invalid detector threshold")
        self._silence = runtime.features(np.zeros(0,"f"))
        self._history = bytearray()
        self._pending = bytearray()
        self._blocked = bytearray()
        self._closed = False
        self._private = False

    def set_private(self, enabled: bool) -> None:
        """Silence all queued and subsequent input until explicitly disabled.

        Already returned audio cannot be recalled. Disabling never clears
        protection from samples that were received while the switch was on.
        """
        if self._closed:
            raise RuntimeError("closed stream")
        if type(enabled) is not bool:
            self.close()
            raise ValueError("expected boolean privacy state")
        if enabled:
            self._pending[:] = bytes(len(self._pending))
            self._blocked[:] = b"\x01"*len(self._blocked)
        self._private = enabled

    def _block(self):
        size = self.block_bytes
        if all(self._blocked[:self.block_samples]):
            result = bytes(size)
        else:
            result = self._predict()
        self._history.extend(self._pending[:size])
        if len(self._history)>self._history_limit:
            del self._history[:-self._history_limit]
        del self._pending[:size]
        del self._blocked[:self.block_samples]
        return result

    def _predict(self):
        size = self.block_bytes
        pcm = self._history + self._pending[:2*size]
        x = np.frombuffer(pcm,dtype="<i2").astype("f")/32768
        candidate = np.frombuffer(self._pending[:size],dtype="<i2").astype(np.int32)[None,:]
        # Never even offer explicitly protected samples to the pass-through branch.
        blocked = np.frombuffer(self._blocked[:self.block_samples],dtype=np.uint8).astype(bool)
        candidate[0,blocked] = 0
        scores, output = self._net.run(["spoken_digit_score","masked_pcm"],{
            "input_features":runtime.features(x), "agent_features":self._silence,
            "privacy_pcm":candidate,
        })
        if (scores.shape!=self._score_shape or not np.isfinite(scores).all()
                or output.shape!=candidate.shape or output.dtype!=np.int32):
            raise ValueError("invalid digit filter response")
        # Refuse a mismatched output. Guard against threshold rounding locally.
        level = (scores.item() if scores.size==1 else
                 np.lib.stride_tricks.sliding_window_view(scores.ravel(),4).mean(-1).max())
        if level>=self._threshold-1e-6:
            result = bytes(size)
        elif not np.array_equal(output,candidate):
            raise ValueError("unexpected outgoing audio")
        else:
            result = output.astype("<i2").tobytes()
        return result

    def push(self, pcm: bytes, *, force_mute: bool=False) -> bytes:
        """Supply mono 16 kHz PCM16 LE. An empty result means more audio is needed."""
        if self._closed:
            raise RuntimeError("closed stream")
        try:
            if (not isinstance(pcm,bytes) or not 0<len(pcm)<=2*runtime.WINDOW or len(pcm)%2
                    or type(force_mute) is not bool):
                raise ValueError("expected complete mono PCM16 samples and boolean force_mute")
            muted = self._private or force_mute
            self._pending.extend(bytes(len(pcm)) if muted else pcm)
            self._blocked.extend(bytes([muted])*(len(pcm)//2))
            out = bytearray()
            while len(self._pending)>=2*self.block_bytes:
                out.extend(self._block())
            return bytes(out)
        except Exception:
            self.close()
            raise

    def finish(self) -> bytes:
        """Preserve the sample clock without exposing a partial decision at disconnect."""
        if self._closed:
            raise RuntimeError("closed stream")
        tail = bytes(len(self._pending))
        self.close()
        return tail

    def close(self):
        for buf in (self._history,self._pending,self._blocked):
            buf[:] = bytes(len(buf))
            buf.clear()
        self._closed = True
