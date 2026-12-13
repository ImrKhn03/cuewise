import pytest
import torch

from model.weightspace import (POSITION_TABLE, apply, combine, cut_window, group_of, interference, relative_change, scaled,
                               task_vector, ties, trim)


def _state(**tensors):
    return {name.replace("__", "."): torch.tensor(values, dtype=torch.float32) for name, values in tensors.items()}


def test_task_vector_plus_base_gives_back_the_trained_model_and_skips_fresh_heads():
    base = _state(encoder__w=[1.0, 2.0], classifier__w=[0.5], floor_head__w=[9.0])
    tuned = _state(encoder__w=[1.5, 1.0], classifier__w=[0.7], floor_head__w=[3.0])
    vector = task_vector(base, tuned, skip=("floor_head",))
    assert set(vector) == {"encoder.w", "classifier.w"}
    rebuilt = apply(base, vector)
    assert torch.allclose(rebuilt["encoder.w"], tuned["encoder.w"]) and torch.allclose(rebuilt["classifier.w"], tuned["classifier.w"])
    assert torch.equal(rebuilt["floor_head.w"], base["floor_head.w"])  # not covered: the base's own


def test_task_vector_ignores_integer_tensors_and_shape_mismatches():
    base = {"steps": torch.tensor([1]), "w": torch.zeros(2), "v": torch.zeros(3)}
    tuned = {"steps": torch.tensor([5]), "w": torch.ones(3), "v": torch.ones(3)}
    assert set(task_vector(base, tuned)) == {"v"}


def test_scaling_a_single_vector_interpolates_between_base_and_trained():
    base, tuned = _state(w=[0.0, 10.0]), _state(w=[10.0, 0.0])
    blended = apply(base, scaled(task_vector(base, tuned), 0.7))
    assert torch.allclose(blended["w"], torch.tensor([7.0, 3.0]))


def test_group_factors_use_the_longest_matching_prefix():
    vector = _state(encoder__layers__0__fc1__weight=[2.0], encoder__layers__1__fc1__weight=[2.0], classifier__0__weight=[2.0])
    out = scaled(vector, 0.5, {"encoder": 0.0, "encoder.layers.1": 2.0})
    assert float(out["encoder.layers.0.fc1.weight"]) == 0.0   # "encoder" matches
    assert float(out["encoder.layers.1.fc1.weight"]) == 2.0   # the longer prefix wins: 2 * 0.5 * 2
    assert float(out["classifier.0.weight"]) == 1.0           # no match: only the scale
    assert float(scaled(vector, 1.0, {"encoder.layers.10": 0.0})["encoder.layers.1.fc1.weight"]) == 2.0  # not a name prefix


def test_equal_scales_of_one_over_n_make_the_average_of_the_models():
    base, a, b = _state(w=[1.0, 1.0]), _state(w=[3.0, 1.0]), _state(w=[1.0, 5.0])
    soup = apply(base, combine([scaled(task_vector(base, m), 0.5) for m in (a, b)]))
    assert torch.allclose(soup["w"], torch.tensor([2.0, 3.0]))


def test_negating_a_vector_moves_away_from_what_the_run_learned():
    base, tuned = _state(w=[1.0]), _state(w=[3.0])
    assert float(apply(base, scaled(task_vector(base, tuned), -0.5))["w"]) == 0.0


def test_trim_keeps_the_largest_share_across_the_whole_vector():
    vector = _state(a=[0.1, -5.0, 0.2, 0.3], b=[4.0, -0.1, 0.05, 0.0])
    kept = trim(vector, 0.25)  # 2 of 8 entries
    assert kept["a"].tolist() == [0.0, -5.0, 0.0, 0.0] and kept["b"].tolist() == [4.0, 0.0, 0.0, 0.0]
    assert trim(vector, 1.0) is vector


def test_ties_elects_a_sign_and_averages_only_the_runs_that_agree():
    # weight 0: all agree (+) -> mean; weight 1: +3 and +1 outvote -2 -> mean of the two; weight 2: only one run moved it
    vectors = [_state(w=[2.0, 3.0, 0.0]), _state(w=[4.0, 1.0, 0.0]), _state(w=[6.0, -2.0, 5.0])]
    merged = ties(vectors, density=1.0)
    assert torch.allclose(merged["w"], torch.tensor([4.0, 2.0, 5.0]))


def test_ties_drops_weights_whose_changes_cancel_exactly():
    merged = ties([_state(w=[1.0]), _state(w=[-1.0])], density=1.0)
    assert float(merged["w"]) == 0.0


def test_interference_reads_same_opposite_and_unrelated_directions():
    a = _state(encoder__layers__0__w=[1.0, 0.0], classifier__w=[2.0, 0.0])
    same = interference(a, a, density=1.0)
    assert abs(same["cosine"] - 1.0) < 1e-9 and same["sign_conflict"] == 0.0
    opposite = interference(a, {k: -v for k, v in a.items()}, density=1.0)
    assert abs(opposite["cosine"] + 1.0) < 1e-9 and opposite["sign_conflict"] == 1.0
    b = _state(encoder__layers__0__w=[0.0, 1.0], classifier__w=[0.0, 3.0])
    unrelated = interference(a, b, density=1.0)
    assert abs(unrelated["cosine"]) < 1e-9 and unrelated["sign_conflict"] is None  # no weight matters to both
    assert set(unrelated["groups"]) == {"encoder.layers.0", "classifier"}


def test_groups_and_relative_change():
    assert group_of("encoder.layers.2.self_attn.q_proj.weight") == "encoder.layers.2"
    assert group_of("encoder.conv1.weight") == "encoder.conv1"
    assert group_of("pool_attention.0.weight") == "pool_attention"
    base = _state(encoder__layers__0__w=[3.0, 4.0], classifier__w=[10.0])
    change = relative_change(base, _state(encoder__layers__0__w=[0.5, 0.0], classifier__w=[1.0]))
    assert abs(change["encoder.layers.0"] - 0.1) < 1e-9 and abs(change["classifier"] - 0.1) < 1e-9


def test_cut_window_keeps_the_last_rows_of_the_position_table_and_shares_every_other_tensor():
    state = {POSITION_TABLE: torch.arange(400 * 2, dtype=torch.float32).reshape(400, 2), "classifier.w": torch.ones(3)}
    cut = cut_window(state, 4)
    assert cut[POSITION_TABLE].shape == (200, 2) and torch.equal(cut[POSITION_TABLE], state[POSITION_TABLE][200:])
    assert cut["classifier.w"] is state["classifier.w"] and state[POSITION_TABLE].shape == (400, 2)  # the original stays whole
    assert torch.equal(cut_window(state, 8)[POSITION_TABLE], state[POSITION_TABLE])
    for bad in (0, 9, 4.011):  # no window, longer than the model's, not a whole number of positions
        with pytest.raises(ValueError):
            cut_window(state, bad)
