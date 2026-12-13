"""Tests for model.live_search's weight arithmetic (no data needed)."""
import torch

from model import live_search as S
from model import weightspace as W


def states():
    base = {"encoder.w": torch.zeros(2), "classifier.b": torch.zeros(1), "floor_head.w": torch.zeros(2)}
    tuned = {"encoder.w": torch.ones(2), "classifier.b": torch.full((1,), 2.0), "floor_head.w": torch.full((2,), 5.0)}
    return base, tuned


def test_body_vector_leaves_fresh_heads_out():
    base, tuned = states()
    assert set(S.body_vector(base, tuned)) == {"encoder.w", "classifier.b"}


def test_scaled_change_keeps_fresh_heads_whole():
    base, tuned = states()
    out = S.with_body(base, tuned, W.scaled(S.body_vector(base, tuned), 1.5))
    assert torch.equal(out["encoder.w"], torch.full((2,), 1.5))
    assert torch.equal(out["classifier.b"], torch.full((1,), 3.0))
    assert torch.equal(out["floor_head.w"], torch.full((2,), 5.0))


def test_adding_a_second_change():
    base, tuned = states()
    other = {"encoder.w": torch.full((2,), -1.0), "classifier.b": torch.zeros(1), "floor_head.w": torch.zeros(2)}
    change = W.combine([S.body_vector(base, tuned), W.scaled(S.body_vector(base, other), 0.5)])
    out = S.with_body(base, tuned, change)
    assert torch.equal(out["encoder.w"], torch.full((2,), 0.5))
