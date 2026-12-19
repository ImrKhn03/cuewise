import numpy as np
import pytest

from cuewise.cue import decide, reply_after_ms
from cuewise.policy import Policy
from model.repeated import READS, Replay, timers, projected, describe


@pytest.mark.parametrize("slope", [0., .2471, 1.5])
def test_replay_matches_runtime_and_cancels_on_resumption(slope):
    rng = np.random.default_rng(42)
    p, q = rng.random((2, 400, 4))
    pause = rng.uniform(.2, 2., len(p))
    p[pause[:, None] <= np.array(READS) / 1000] = np.nan
    thresholds = np.array([.21, .5, .6441, .9])
    actual = timers(p, q, thresholds, slope)
    for j, threshold in enumerate(thresholds):
        policy = Policy(end_of_turn_threshold=threshold, silence_slope=slope, reply_timeout_ms=1500)
        for i in range(len(p)):
            at = 1500
            for k, ms in enumerate(READS):
                if at <= ms or pause[i] <= ms / 1000:
                    break
                scores = {"end_of_turn": p[i, k], "will_continue": q[i, k]}
                at = ms if decide(scores, policy, False, ms) == "end_turn" else reply_after_ms(scores, policy)
            assert actual[i, j] == at


def test_signed_projection_and_timer_boundary():
    scores = np.full((2, 4, 5), .5)
    scores[0, :, 1] = .8
    scores[1, :, 1] = .2
    data = Replay(np.array([1.5, .20]), np.array([True, False]), scores, np.arange(2))
    p, q = projected(data, "full", 1.)
    np.testing.assert_allclose(p, 1 - q)
    due = timers(p, q, np.array([.5]), 0)[:, 0]
    np.testing.assert_array_equal(due, [1500, 200])
    assert describe(data, due)["cuts"] == 0
    assert describe(data, due)["missed"] == 1


def test_compression_reconstructs_redundant_channels_and_keeps_source():
    import torch
    from model.narrow import compress
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(100, 3, generator=gen)
    x = torch.cat([x, 2 * x[:, :1] + 1], dim=1)
    w1, b1 = torch.eye(4), torch.zeros(4)
    w2 = torch.randn(3, 4, generator=gen)
    b2 = torch.randn(3, generator=gen)
    expected = x @ w2.T + b2
    a, b, c, d = compress(x, w1, b1, w2, b2, 3, damping=1e-6)
    torch.testing.assert_close((x @ a.T + b) @ c.T + d, expected, atol=5e-5, rtol=1e-5)
    assert torch.equal(x @ w2.T + b2, expected)
    with pytest.raises(ValueError):
        compress(x, w1, b1, w2, b2, 4)


def test_copy_changes_only_finish_bias_and_adds_signed_projection(tmp_path):
    from pathlib import Path
    import onnx
    from onnx import numpy_helper as nh
    from model.copy_readout import build, edit
    from cuewise import Cuewise
    source = Path("runs/endpoint-v08/cuewise-pause.int8.onnx")
    if not source.exists():
        pytest.skip("local Cuewise INT8 export unavailable")
    output = tmp_path / "candidate.onnx"
    before = {t.name: nh.to_array(t) for t in onnx.load(source).graph.initializer}
    with pytest.raises(FileExistsError):
        build(source, source, .5)
    build(source, output, .5, .55, .2)
    candidate = onnx.load(output)
    after = {t.name: nh.to_array(t) for t in candidate.graph.initializer}
    assert set(after) - set(before) == {"copy.weight", "copy.scale"}
    assert [k for k, v in before.items() if not np.array_equal(v, after[k])] == ["model.classifier.6.bias"]
    np.testing.assert_array_equal(after["copy.weight"], -before["model.continue_head.6.weight_Transposed_quantized"])
    with pytest.raises(ValueError):
        edit(candidate, .125)
    with pytest.raises(ValueError):
        edit(onnx.load(source), 0.)
    graph = Cuewise.load(output)
    assert graph.policy.threshold == .55 and graph.policy.silence_slope == .2
    x = np.random.default_rng(42).standard_normal(32000).astype(np.float32)
    a, b = Cuewise.load(source).predict(x), graph.predict(x)
    assert a.will_continue == b.will_continue
    from cuewise.cue import log_odds
    assert log_odds(b.end_of_turn) == pytest.approx(log_odds(a.end_of_turn) - .5 * log_odds(a.will_continue), abs=1e-5)


def test_scale_encoder_does_not_mix_heads_or_unrelated_shapes():
    import torch
    from model.base_edit import scale_encoder
    a = {"encoder.x": torch.tensor([1.]), "classifier.w": torch.tensor([10.])}
    b = {"encoder.x": torch.tensor([3.]), "classifier.w": torch.tensor([2.])}
    assert scale_encoder(a, b, .75) == {"encoder.x": torch.tensor([2.5]), "classifier.w": torch.tensor([2.])}
    with pytest.raises(ValueError):
        scale_encoder(a, {**b, "encoder.x": torch.zeros(2)}, .875)
