import math

import torch

from model.data import IGNORE
from model.headfit import batches, body_id, fit, fitted_score, on_summaries, summarize
from model.network import CuewiseNet


def summaries(n: int, seed: int) -> dict:
    """Summaries that carry their floor label, backchannel (0) or barge-in (1), in their first number."""
    generator = torch.Generator().manual_seed(seed)
    pooled = torch.randn(n, 384, generator=generator)
    floor = torch.randint(0, 2, (n,), generator=generator)
    pooled[:, 0] += 4.0 * (2 * floor - 1)
    nan = torch.full((n,), math.nan)
    return {"pooled": pooled, "floor": floor, "end_of_turn": nan, "will_continue": nan, "complete": nan}


def test_a_head_fitted_on_summaries_learns_its_skill_and_nothing_else_changes():
    torch.manual_seed(0)
    model = CuewiseNet()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = fit(on_summaries(model), summaries(600, 1), {"overlaps": summaries(300, 2)}, ("floor_head",), epochs=8, batch=64)
    assert result["before"]["score"] < 0.7 and result["after"]["score"] > 0.95 and result["best_epoch"] > 0
    after = model.state_dict()
    assert all(torch.equal(after[k], before[k]) for k in after if not k.startswith("floor_head"))
    assert any(not torch.equal(after[k], before[k]) for k in after if k.startswith("floor_head"))


def test_a_fit_that_never_improves_keeps_the_heads_it_started_with():
    torch.manual_seed(0)
    model = CuewiseNet()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    noise = summaries(200, 3); noise["floor"] = torch.randint(0, 2, (200,), generator=torch.Generator().manual_seed(4))
    val = summaries(200, 5)
    val["floor"] = (model.floor_head(val["pooled"])[:, 1] > model.floor_head(val["pooled"])[:, 0]).long()  # the start is perfect here
    result = fit(on_summaries(model), noise, {"overlaps": val}, ("floor_head",), epochs=3)
    assert result["best_epoch"] == 0 and all(torch.equal(model.state_dict()[k], before[k]) for k in before)


def test_summaries_are_exactly_what_the_body_hands_the_heads():
    torch.manual_seed(0)
    model = CuewiseNet().eval()
    clips = [{"input_features": torch.randn(80, 800), "end_of_turn": torch.tensor(1.0), "will_continue": torch.tensor(0.0),
              "floor": torch.tensor(IGNORE), "complete": torch.tensor(math.nan), "id": str(i)} for i in range(3)]
    with torch.no_grad():
        expected = model(torch.stack([c["input_features"] for c in clips]))
    arrays = summarize(model, clips, torch.device("cpu"), batch=2)
    assert arrays["pooled"].shape == (3, 384) and arrays["floor"].tolist() == [IGNORE] * 3
    name = body_id(model)
    with torch.no_grad():
        got = on_summaries(model)(next(batches(arrays, 8))["input_features"])
    assert all(torch.allclose(got[k], expected[k], atol=1e-5) for k in expected)
    assert body_id(model) == name and len(name) == 12


def test_fitted_heads_are_judged_only_on_their_own_numbers():
    reports = {"calls": {"end_of_turn": {"auroc": 0.9}, "will_continue": {"auroc": 0.7}, "floor": {"auroc_barge_in": 0.8}},
               "overlaps": {"end_of_turn": {"auroc": None}, "will_continue": {"auroc": None}, "floor": {"auroc_barge_in": 0.6}}}
    assert abs(fitted_score(reports, ("floor_head",)) - 0.7) < 1e-9
    assert abs(fitted_score(reports, ("classifier", "continue_head")) - 0.8) < 1e-9
    assert fitted_score(reports, ("complete_head",)) == 0.0
