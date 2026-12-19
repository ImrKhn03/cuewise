import numpy as np
import pytest

from cuewise import Cue, DraftTracker, Mask, RedactionStream, Word, word_masks


def test_drafts_only_reused_when_final_text_matches_and_caller_finished():
    t = DraftTracker()
    c = Cue(action="wait", sentence_complete=0.92, will_continue=0.15)
    assert t.update("Book a car", c) == "wait"
    assert t.update("Book a car", c) == "start"
    assert t.update("Book a car", c) == "keep"
    assert t.update("Book a car tomorrow", c) == "cancel"
    assert t.update("Book a car tomorrow", c) == "start"
    assert t.update("Book a car tomorrow", Cue(action="end_turn"), final=True) == "use"
    assert t.update("Book a car", Cue(action="hold"), final=True) == "wait"


def test_redaction_straddles_packets_and_mute_overrides_tone():
    stream = RedactionStream(8000)
    pcm = np.full(8000, 123, "<i2").tobytes()
    stream.push(pcm[:8000])
    masks = word_masks([Word("Test!", .1, .9), Word("123", .3, .6), Word("Alice", .7, .8)],
                       sensitive=[2], bleep=["test"], padding_ms=0)
    first = stream.release(.5, masks)
    stream.push(pcm[8000:])
    raw = np.frombuffer(first + stream.release(1., []), "<i2")
    assert len(raw) == 8000 and (raw[:800] == 123).all() and (raw[7200:] == 123).all()
    assert (raw[2400:4800] == 0).all() and (raw[5600:6400] == 0).all()
    assert raw[800:2400].max() > 3000
    with pytest.raises(ValueError, match="late"):
        stream.release(1., [Mask(0, 1)])
    with pytest.raises(ValueError):
        stream.release(2., [])
