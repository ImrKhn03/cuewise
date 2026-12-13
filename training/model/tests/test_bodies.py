import json

import torch
from safetensors.torch import save_file
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from model.bodies import POSITIONS, PREFIX, SEGMENTS, describe, fit_head, measure, open_encoder, pick, start_from
from model.network import net_for


def test_an_open_whisper_file_is_rebuilt_from_its_tensors_alone(tmp_path):
    torch.manual_seed(0)
    config = WhisperConfig(d_model=128, num_mel_bins=80, encoder_layers=3, encoder_attention_heads=2, encoder_ffn_dim=256,
                           max_source_positions=60, decoder_layers=1, decoder_attention_heads=1, decoder_ffn_dim=8)
    original = WhisperEncoder(config).eval()
    state = {PREFIX + k: v for k, v in original.state_dict().items()}
    state["model.decoder.embed_tokens.weight"] = torch.zeros(4, 128)   # the rest of the file is ignored
    save_file(state, str(tmp_path / "model.safetensors"))
    rebuilt = open_encoder(tmp_path / "model.safetensors").eval()
    assert (rebuilt.config.d_model, rebuilt.config.encoder_layers, rebuilt.config.max_source_positions) == (128, 3, 60)
    features = torch.randn(2, 80, 120)
    with torch.no_grad():
        assert torch.allclose(rebuilt(input_features=features).last_hidden_state,
                              original(input_features=features).last_hidden_state, atol=1e-6)


def test_the_description_reads_the_end_of_the_clip_in_both_layouts():
    width = 4
    trailing = torch.zeros(1, POSITIONS, width)
    trailing[:, -SEGMENTS[0]:] = 1.0                       # only the last 0.5 s is "on"
    leading = torch.zeros(1, 1500, width)
    leading[:, POSITIONS - SEGMENTS[0]:POSITIONS] = 1.0    # the same half second, in a clip that sits at the start
    leading[:, POSITIONS:] = 9.0                           # the padding after the clip must never be read
    a, b = describe((trailing, trailing, trailing), leading=False), describe((leading, leading, leading), leading=True)
    assert a.shape == b.shape == (1, 2 * len(SEGMENTS) * width)
    assert torch.allclose(a, b)
    assert torch.allclose(a[0, :width], torch.ones(width))                          # last 0.5 s
    assert torch.allclose(a[0, width:2 * width], torch.full((width,), SEGMENTS[0] / SEGMENTS[1]))   # last 2 s


def test_a_body_with_a_cut_window_is_described_over_the_stretch_it_has():
    short = torch.ones(1, 100, 4)                          # a 2 s body
    assert describe((short, short, short), leading=False).shape == (1, 24)


def test_the_fitted_head_learns_and_repeats_itself():
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(600, 12, generator=generator)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).float()
    first, second = fit_head(x, y, epochs=15)(x), fit_head(x, y, epochs=15)(x)
    assert torch.equal(first, second)
    assert ((first > 0).float() == y).float().mean() > 0.95


def test_only_pauses_with_a_known_answer_are_picked_in_a_fixed_order(tmp_path):
    rows = [{"id": f"p{i}", "event": "pause", "end_of_turn": bool(i % 2), "pause_s": 1.0} for i in range(6)]
    rows += [{"id": "o", "event": "overlap", "end_of_turn": None}, {"id": "u", "event": "pause", "end_of_turn": None}]
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    all_of_them, some = pick(path, None), pick(path, 4)
    assert {r["id"] for r in all_of_them} == {f"p{i}" for i in range(6)}
    assert [r["id"] for r in some] == [r["id"] for r in all_of_them[:4]] == [r["id"] for r in pick(path, 4)]


def test_scores_are_measured_by_the_benchmark_rules():
    records = [{"end_of_turn": False, "pause_s": 0.6}] * 5 + [{"end_of_turn": True, "pause_s": 2.0}] * 5
    right = measure(torch.tensor([-6.0] * 5 + [6.0] * 5), records)
    wrong = measure(torch.tensor([6.0] * 5 + [-6.0] * 5), records)
    assert right["auroc"] == 1.0 and wrong["auroc"] == 0.0
    assert right["cutoffs_at_300ms"] == 0.0
    assert wrong["cutoffs_at_300ms"] == 1.0   # to reply within 300 ms it must fire on everything, so every pause is cut


def test_an_open_body_becomes_a_cuewise_start_with_a_short_window(tmp_path):
    torch.manual_seed(0)
    config = WhisperConfig(d_model=128, num_mel_bins=80, encoder_layers=3, encoder_attention_heads=2, encoder_ffn_dim=256,
                           max_source_positions=300, decoder_layers=1, decoder_attention_heads=1, decoder_ffn_dim=8)
    original = WhisperEncoder(config)
    save_file({PREFIX + k: v for k, v in original.state_dict().items()}, str(tmp_path / "model.safetensors"))
    state = start_from(tmp_path / "model.safetensors", seconds=2)
    model = net_for(state)                                  # the training code rebuilds it from the state alone
    model.load_state_dict(state)
    assert model.window_seconds == 2 and model.classifier[0].in_features == 128
    assert torch.equal(state["encoder.layers.2.fc1.weight"], original.state_dict()["layers.2.fc1.weight"])
    assert torch.equal(state["encoder.embed_positions.weight"], original.state_dict()["embed_positions.weight"][:100])
    assert torch.equal(start_from(tmp_path / "model.safetensors", seconds=2)["classifier.0.weight"], state["classifier.0.weight"])
    with torch.no_grad():
        assert model.eval()(torch.randn(2, 80, 800))["end_of_turn"].shape == (2,)
