import pytest
import torch
from torch.utils.data import Dataset

from model.network import CuewiseNet
from model.reseat import HEADS, cut_model, fit_heads, gaps, heads_of, sample, summaries


class Clips(Dataset):
    """Random features standing in for audio clips, in the shape `model.train.collate` stacks."""
    def __init__(self, count: int):
        self.features = torch.randn(count, 80, 800, generator=torch.Generator().manual_seed(1))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict:
        nan = torch.tensor(float("nan"))
        return {"input_features": self.features[index], "end_of_turn": nan, "will_continue": nan,
                "floor": torch.tensor(-100), "complete": nan, "id": str(index)}


def test_both_bodies_summarize_the_same_clips_row_for_row():
    torch.manual_seed(0)
    whole = CuewiseNet().eval()
    cut = cut_model(whole, 2)
    assert cut.window_seconds == 2 and set(heads_of(cut)) == {"classifier", "continue_head", "floor_head"}
    a, b = summaries(whole, cut, Clips(24), torch.device("cpu"), batch=16)
    assert a.shape == b.shape == (24, 384) and not torch.allclose(a, b)   # the two bodies read different stretches
    with torch.no_grad():
        assert torch.allclose(a[17], whole.pooled(Clips(24).features[17:18])[0], atol=1e-5)
        assert torch.allclose(b[17], cut.pooled(Clips(24).features[17:18])[0], atol=1e-5)


def test_reseating_moves_only_the_heads_and_brings_their_answers_to_the_whole_models():
    torch.manual_seed(0)
    whole = CuewiseNet().eval()
    cut = cut_model(whole, 2)
    a = torch.randn(512, 384)                                   # the whole body's summaries of some clips
    b = a + 0.5 * torch.randn(384) + 0.3 * a.roll(1, dims=1)    # the cut body's: shifted and mixed, the same clips
    body = {k: v.clone() for k, v in cut.state_dict().items() if not k.startswith(HEADS)}
    report = fit_heads(whole, cut, a, b, epochs=60, lr=1e-3)
    assert set(report) == set(heads_of(cut))
    assert all(r["after"] < 0.5 * r["before"] for r in report.values()), report
    assert gaps(whole, cut, a, b) == {name: r["after"] for name, r in report.items()}
    assert all(torch.equal(cut.state_dict()[k], v) for k, v in body.items())   # the body is as the cut left it
    assert not any(module.training for module in heads_of(cut).values())


def test_reseating_refuses_summaries_of_different_clips():
    whole = CuewiseNet()
    with pytest.raises(ValueError, match="same clips"):
        fit_heads(whole, cut_model(whole, 2), torch.zeros(4, 384), torch.zeros(3, 384))


def test_the_sample_of_a_set_is_the_same_every_time_and_whole_when_small():
    clips = Clips(10)
    assert sample(clips, 20) is clips and sample(clips, None) is clips
    first, again = sample(clips, 4), sample(clips, 4)
    assert first.indices == again.indices == sorted(first.indices) and len(first) == 4
