import numpy as np
import torch

from model.fit_merge import Mix, draws, fit, held_out, split
from model.weightspace import apply, combine, scaled, task_vector


class Tiny(torch.nn.Module):
    """Two parts (encoder.layers.0 and classifier), the output named as the real model names it."""

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.ModuleDict({"layers": torch.nn.ModuleList([torch.nn.Linear(4, 4)])})
        self.classifier = torch.nn.Linear(4, 1)

    def forward(self, x):
        return {"end_of_turn": self.classifier(torch.tanh(self.encoder["layers"][0](x))).squeeze(-1)}


def state(seed: int) -> dict:
    torch.manual_seed(seed)
    return {k: v.clone() for k, v in Tiny().state_dict().items()}


def test_at_its_starting_scales_the_mix_is_the_hand_written_merge():
    base, runs = state(0), {"one": state(1), "two": state(2)}
    mix = Mix(base, runs, {"one": 0.7, "two": 0.2}, skip=())
    by_hand = apply(base, combine([scaled(task_vector(base, runs["one"]), 0.7), scaled(task_vector(base, runs["two"]), 0.2)]))
    assert mix.parts == ["encoder.layers.0", "classifier"] and mix.scales.shape == (2, 2)
    for name, tensor in mix.state().items():
        assert torch.allclose(tensor, by_hand[name], atol=1e-6)


def test_fitting_moves_only_the_scales_and_reaches_the_labels():
    base, right, wrong = state(0), state(1), state(2)
    model = Tiny()
    model.load_state_dict(right)
    x = torch.randn(600, 4, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        y = (model(x)["end_of_turn"] > 0).float()
    y[::50] = float("nan")  # pauses without a label are never drawn
    draw = torch.where(torch.isnan(y), 0.0, 1.0)
    mix = Mix(base, {"right": right, "wrong": wrong}, {"right": 0.0, "wrong": 0.0}, skip=())
    before = {k: v.clone() for k, v in mix.changes.items()}
    losses = fit(mix, Tiny(), x.to(torch.float16), y, draw, steps=300, batch=32, lr=0.05, pull=0.0)
    assert np.mean(losses[-20:]) < 0.6 * np.mean(losses[:20])
    labelled = ~torch.isnan(y)

    def agreement(weights: dict) -> float:
        net = Tiny()
        net.load_state_dict(weights)
        with torch.no_grad():
            return float(((net(x)["end_of_turn"] > 0).float() == y)[labelled].float().mean())

    assert agreement(mix.state()) > max(0.75, agreement(base) + 0.15)  # four scales alone take the base to the labels
    assert all(torch.equal(before[k], mix.changes[k]) for k in before)  # the runs' changes themselves never move


def test_new_heads_are_copied_whole_from_the_named_run():
    base, runs = state(0), {"one": state(1), "two": state(2)}
    mix = Mix(base, runs, {"one": 0.5, "two": 0.5}, heads_from="two", skip=("classifier",))
    assert mix.parts == ["encoder.layers.0"]
    assert torch.equal(mix.state()["classifier.weight"], runs["two"]["classifier.weight"])


def test_halves_keep_a_recording_together_and_the_same_recording_in_the_same_half_across_sets():
    rows = [{"id": f"{s}-{i}", "session": s, "speaker": "x"} for s, n in (("r1", 40), ("r2", 30), ("r3", 20), ("r4", 10)) for i in range(n)]
    known: dict = {}
    by, halves = split(rows, known)
    assert by == "session" and halves.count("a") == 50 and halves.count("b") == 50
    assert all(len({h for r, h in zip(rows, halves) if r["session"] == s}) == 1 for s in ("r1", "r2", "r3", "r4"))
    again = split(list(reversed(rows)), known)[1]
    assert again == list(reversed(halves))
    two = [{"id": str(i), "session": "one", "speaker_global": "ab"[i % 2]} for i in range(10)]
    assert split(two, {})[0] == "speaker"
    clips = [{"id": str(i), "session": "one", "speaker": "tts"} for i in range(200)]
    by, halves = split(clips, {})
    assert by == "clip" and 70 < halves.count("a") < 130


def test_a_fitted_build_is_scored_on_each_half_by_the_other_halfs_fit():
    targets = np.array([1.0, 0.0, 1.0, 0.0] * 2)
    halves = np.array(["a"] * 4 + ["b"] * 4)
    good, bad = np.array([0.9, 0.1, 0.8, 0.2] * 2), np.array([0.1, 0.9, 0.2, 0.8] * 2)
    report = held_out(good, targets, ["s"] * 8, halves, {"a": good, "b": bad})
    assert report["s"]["n"] == 8 and report["s"]["auroc"] == 0.5  # 1.0 on half a, 0.0 on half b


def test_every_set_is_drawn_as_often_as_any_other_times_its_weight():
    sets = ["big"] * 6 + ["small"] * 2
    halves = np.array(["a", "a", "a", "a", "b", "b", "a", "b"])
    targets = torch.tensor([1.0, 0.0, 1.0, float("nan"), 1.0, 0.0, 1.0, 0.0])
    draw = draws(sets, halves, targets, "a", {})
    assert draw[3] == 0 and draw[4] == 0 and draw[7] == 0          # no label, or the other half
    assert torch.isclose(draw[:3].sum(), draw[6])                  # three pauses of one set weigh what one of the other does
    heavier = draws(sets, halves, targets, "ab", {"small": 3.0})
    assert torch.isclose(heavier[6:].sum(), 3 * heavier[:6].sum())
