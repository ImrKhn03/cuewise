import torch
from torch import nn

from model.data import IGNORE
from model.protect import build, fisher, normalised, protected, share_moved


def _state(**tensors):
    return {name.replace("__", "."): torch.tensor(values, dtype=torch.float32) for name, values in tensors.items()}


def test_strength_zero_is_plain_task_arithmetic_and_protected_weights_move_less():
    change = _state(encoder__w=[1.0, 1.0, 1.0], encoder__steps=[4.0])
    skill, protect = _state(encoder__w=[1.0, 1.0, 0.0]), _state(encoder__w=[0.0, 1.0, 1.0])
    assert torch.equal(protected(change, skill, protect, 0.0)["encoder.w"], change["encoder.w"])
    moved = protected(change, skill, protect, 3.0)
    assert torch.allclose(moved["encoder.w"], torch.tensor([1.0, 0.25, 0.0]), atol=1e-6)  # only the skill, both, only the protected
    assert torch.equal(moved["encoder.steps"], change["encoder.steps"])                   # no sensitivity: moves in full


def test_build_scales_the_change_and_takes_fresh_heads_whole_from_the_tuned_run():
    base = _state(encoder__w=[0.0, 0.0], classifier__w=[1.0], floor_head__w=[9.0])
    tuned = _state(encoder__w=[2.0, 2.0], classifier__w=[3.0], floor_head__w=[5.0])
    even = {"encoder.w": torch.ones(2), "classifier.w": torch.ones(1)}
    half = build(base, tuned, even, even, 0.5, 0.0)
    assert torch.allclose(half["encoder.w"], torch.tensor([1.0, 1.0])) and float(half["classifier.w"]) == 2.0
    assert float(half["floor_head.w"]) == 5.0
    assert all(torch.equal(build(base, tuned, even, even, 1.0, 0.0)[n], tuned[n]) for n in tuned)
    guarded = build(base, tuned, {**even, "encoder.w": torch.tensor([1.0, 1.0])}, {**even, "encoder.w": torch.tensor([0.0, 1.0])}, 1.0, 1.0)
    assert torch.allclose(guarded["encoder.w"], torch.tensor([2.0, 1.0]), atol=1e-6)
    assert share_moved(base, tuned, tuned) == 1.0 and 0.49 < share_moved(base, tuned, half) < 0.51


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(3, 1, bias=False)
        self.unused = nn.Parameter(torch.ones(2))

    def forward(self, x):
        logit = self.body(x).squeeze(-1)
        return {"end_of_turn": logit, "will_continue": logit * 0.0, "floor": torch.zeros(len(x), 3) + logit[:, None] * 0.0}


def test_fisher_is_zero_for_weights_the_loss_never_touches_and_stops_after_enough_clips():
    torch.manual_seed(0)
    def batch(n):
        x = torch.randn(n, 3); x[:, 2] = 0.0   # the third input is always silent: its weight cannot matter
        return {"id": [str(i) for i in range(n)], "input_features": x, "end_of_turn": (x[:, 0] > 0).float(),
                "will_continue": torch.full((n,), float("nan")), "floor": torch.full((n,), IGNORE)}
    seen = []
    def loader():
        for _ in range(10):
            seen.append(1); yield batch(4)
    result = fisher(Tiny(), loader(), torch.device("cpu"), examples=12)
    assert len(seen) == 3
    assert (result["body.weight"][0, :2] > 0).all() and float(result["body.weight"][0, 2]) == 0.0
    assert torch.equal(result["unused"], torch.zeros(2))
    scaled = normalised(result)
    total = sum(float(v.sum()) for v in scaled.values()) / sum(v.numel() for v in scaled.values())
    assert abs(total - 1.0) < 1e-5
