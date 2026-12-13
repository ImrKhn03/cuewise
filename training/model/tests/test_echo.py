import json

import numpy as np
import soundfile as sf
import torch

from model.echo import LAGS, NOW, EchoNet, judge, lagged, likeness
from model.echo_data import HEARD, KINDS, RATE, EchoDataset, echo_of, gate, heard, mix, rms


def voice(seconds=8.0, seed=0, start=0.0):
    """Bursts of noise with a moving pitch: enough like speech for spectra to be compared."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    syllables = (np.sin(2 * np.pi * (2.0 + rng.uniform(0, 1.5)) * t + rng.uniform(0, 6)) > 0.2) & (t >= start)
    tone = sum(np.sin(2 * np.pi * f * t * (1 + 0.1 * np.sin(2 * np.pi * rng.uniform(0.3, 0.9) * t))) for f in rng.uniform(150, 3000, 6))
    return (0.05 * syllables * (tone + rng.standard_normal(len(t)))).astype(np.float32)


def test_gate_silences_what_is_far_below_the_speech_and_keeps_the_speech():
    audio = np.concatenate([0.0005 * np.random.default_rng(0).standard_normal(RATE), voice(1.0, 1)[:RATE] + 0.1]).astype(np.float32)
    out = gate(audio)
    assert not out[: RATE // 2].any() and np.array_equal(out[-RATE // 2:], audio[-RATE // 2:])


def test_an_echo_is_the_agent_late_and_at_the_asked_level_and_silence_gives_none():
    agent = voice(8.0, 2)
    echo = echo_of(agent, np.random.default_rng(3), level=0.01)
    assert echo.shape == agent.shape and echo.dtype == np.float32 and abs(rms(echo[-3 * RATE:]) - 0.01) < 1e-4
    assert not echo_of(np.zeros(RATE, np.float32), np.random.default_rng(0), 0.1).any()
    a, b = echo_of(agent, np.random.default_rng(4), 0.01), echo_of(agent, np.random.default_rng(5), 0.01)
    assert not np.allclose(a, b)                                        # another room, another delay


def test_labels_follow_what_can_be_heard_in_the_microphone():
    agent, caller, silent = voice(8.0, 2), voice(8.0, 6), 0.0003 * np.random.default_rng(1).standard_normal(8 * RATE).astype(np.float32)
    labels = [mix(silent, agent, "agent_alone", True, np.random.default_rng(s), rough=False)[2] for s in range(40)]
    assert 0.5 < np.mean(labels) < 1.0                                  # most get an audible echo, some get none
    microphone, reference, label, over = mix(silent, agent, "agent_alone", True, np.random.default_rng(0), rough=False)
    assert (label == 1.0) == (over is not None and rms(microphone[-RATE:]) > 1.4 * rms(silent[-RATE:]))
    for seed in range(10):                                              # the caller's own voice is never an echo
        assert mix(caller, agent, "double_talk", True, np.random.default_rng(seed))[2] == 0.0
        assert mix(caller, agent, "caller_alone", True, np.random.default_rng(seed))[2] == 0.0
    microphone, reference, label, over = mix(caller, agent, "caller_alone", False, np.random.default_rng(0), rough=False)
    assert not reference.any() and over is None and np.array_equal(microphone, caller)   # an agent that says nothing


def test_likeness_finds_an_echo_at_its_delay_and_not_another_voice():
    agent = voice(8.0, 2)
    echo = np.concatenate([np.zeros(int(0.2 * RATE), np.float32), agent])[: len(agent)] * 0.3
    pair = lambda microphone: (torch.from_numpy(heard(microphone))[None], torch.from_numpy(heard(agent))[None])
    ridge = lagged(*pair(echo))[0, :, -NOW:].mean(dim=1)
    assert ridge.shape == (LAGS + 1,) and abs(int(ridge.argmax()) - 20) <= 1          # 0.2 s = 20 frames
    assert float(likeness(*pair(echo))) > float(likeness(*pair(voice(8.0, 9)))) + 0.2
    silence = torch.from_numpy(heard(np.zeros(8 * RATE, np.float32)))[None]
    assert float(likeness(pair(echo)[0], silence).abs()) < 1e-4                        # an agent that says nothing


def test_network_gives_one_logit_per_clip_and_judging_sets_the_cutoff_on_real_interruptions():
    torch.manual_seed(0)
    net = EchoNet()
    out = net(torch.randn(3, 80, HEARD), torch.randn(3, 80, HEARD))
    assert out.shape == (3,) and sum(p.numel() for p in net.parameters()) < 500_000
    kinds = np.array([0] * 100 + [1] * 100 + [2] * 50)
    labels = np.array([1.0] * 80 + [0.0] * 170)
    scores = np.concatenate([np.linspace(0.5, 1.0, 80), np.full(20, 0.05), np.linspace(0.0, 0.6, 100), np.full(50, 0.1)])
    over = np.concatenate([np.linspace(5, 40, 80), np.full(170, np.nan)])
    report = judge(scores, labels, kinds, over)
    assert abs(report["cutoff"] - 0.594) < 0.01                                        # 1% of the 100 interruptions lie above it
    assert 0.75 < report["caught"] < 0.85 and report["caller_alone_called_echo"] == 0.0 and report["silence_called_echo"] == 0.0
    assert report["caught_by_loudness"]["25-41 dB"] == 1.0 and report["caught_by_loudness"]["5-15 dB"] < 0.5


def test_dataset_pairs_the_two_sides_and_check_clips_never_change(tmp_path):
    audio = tmp_path / "calls" / "audio"; audio.mkdir(parents=True)
    sf.write(audio / "s.ch0.flac", voice(12.0, 2), RATE); sf.write(audio / "s.ch1.flac", 0.0003 * np.random.default_rng(1).standard_normal(12 * RATE), RATE)
    rows = [{"id": f"r{i}", "kind": kind, "audio_path": "calls/audio/s.ch1.flac", "agent_path": "calls/audio/s.ch0.flac", "audio_start": 2.0,
             "audio_end": 10.0, "agent_active": True} for i, kind in enumerate(KINDS)]
    (tmp_path / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    data = EchoDataset(tmp_path / "val.jsonl", tmp_path, train=False)
    first, again = data[0], data[0]
    assert first["caller"].shape == first["agent"].shape == (80, HEARD) and int(first["kind"]) == 0
    assert torch.equal(first["caller"], again["caller"]) and float(first["label"]) == float(again["label"])
    assert float(data[1]["label"]) == 0.0 and float(data[2]["label"]) == 0.0


def test_the_echo_skill_ships_in_the_model_file_as_a_second_input_and_one_more_output(tmp_path):
    import onnxruntime as ort
    from model.export import OUTPUTS, export
    from model.network import N_FRAMES, N_MELS, CuewiseNet
    torch.manual_seed(0)
    report = export(CuewiseNet(), tmp_path / "with-echo", echo=EchoNet().state_dict())
    assert report["inputs"] == ["input_features", "agent_features"] and report["outputs"] == [*OUTPUTS, "echo"]
    assert report["fp32"]["max_abs_diff_by_output"]["echo"] < 1e-3 and report["fp32"]["max_abs_diff_vs_torch"] < 1e-4
    session = ort.InferenceSession(str(tmp_path / "with-echo.int8.onnx"), providers=["CPUExecutionProvider"])
    caller = torch.randn(2, N_MELS, N_FRAMES).numpy()
    silent_agent = np.repeat(heard(np.zeros(8 * RATE, np.float32))[None, :, -1:], N_FRAMES, axis=2).repeat(2, axis=0)   # an agent that says nothing
    out = dict(zip(report["outputs"], session.run(None, {"input_features": caller, "agent_features": silent_agent})))
    assert out["echo"].shape == (2,) and 0.0 <= float(out["echo"][0]) <= 1.0 and out["end_of_turn"].shape == (2,)
    plain = export(CuewiseNet(), tmp_path / "plain")                                       # without the echo skill: one input, as before
    assert plain["inputs"] == ["input_features"] and plain["outputs"] == list(OUTPUTS)


def test_the_runtime_feeds_the_agents_audio_to_a_model_with_the_echo_skill(tmp_path):
    from cuewise import Cuewise
    from model.export import export
    from model.network import CuewiseNet
    torch.manual_seed(0)
    export(CuewiseNet(), tmp_path / "with-echo", echo=EchoNet().state_dict())
    cw = Cuewise.load(tmp_path / "with-echo.int8.onnx")
    assert cw.hears_agent and "echo" in cw.heads
    agent = voice(4.0, 2)
    echo = np.concatenate([np.zeros(int(0.2 * RATE), np.float32), agent])[: len(agent)] * 0.3
    with_agent = cw.predict(echo, agent_speaking=True, agent_audio=agent)
    without = cw.predict(echo, agent_speaking=True)
    assert 0.0 <= with_agent.echo <= 1.0 and with_agent.echo != without.echo        # what the agent said reaches the model
    s = cw.session()
    s.agent_speaking(True)
    s.push_agent_audio(agent)
    for start in range(0, len(echo), 1600):                                        # the call, 0.1 s at a time
        s.push_audio(echo[start:start + 1600])
    assert abs(s.tick().echo - with_agent.echo) < 1e-5                              # a session keeps the two sides in step


def test_floor_clips_can_be_read_with_the_other_sides_voice_coming_back(tmp_path):
    from model.data import PauseDataset
    from model.echoed import EchoedPauses, with_echo
    audio = tmp_path / "calls" / "audio"; audio.mkdir(parents=True)
    sf.write(audio / "s.ch0.flac", voice(12.0, 2), RATE); sf.write(audio / "s.ch1.flac", voice(12.0, 6, start=9.0), RATE)
    sf.write(audio / "solo.flac", voice(12.0, 7), RATE)
    row = lambda name, path: {"id": name, "event": "overlap", "overlap_class": "barge_in", "audio_path": path, "audio_start": 2.0, "audio_end": 10.0}
    (tmp_path / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (row("a", "calls/audio/s.ch1.flac"), row("b", "calls/audio/solo.flac"))))
    plain, echoed = PauseDataset(tmp_path / "val.jsonl", tmp_path), EchoedPauses(tmp_path / "val.jsonl", tmp_path)
    clean, mixed = plain.audio(plain.records[0]), echoed.audio(echoed.records[0])
    assert mixed.shape == clean.shape and not np.allclose(mixed, clean)
    assert rms(mixed[: RATE]) > 10 * rms(clean[: RATE])                              # the caller is silent there: only the echo
    added = mixed - clean
    assert 0.01 < rms(added) / np.sqrt(np.square(clean.reshape(-1, 320)).mean(axis=1).max()) < 0.6   # 6 to 36 dB under the caller's loudest
    assert np.array_equal(mixed, echoed.audio(echoed.records[0]))                    # the same every time
    other = EchoedPauses(tmp_path / "val.jsonl", tmp_path, seed=1)
    assert not np.allclose(mixed, other.audio(other.records[0]))                     # another pass, another room
    assert np.array_equal(echoed.audio(echoed.records[1]), plain.audio(plain.records[1]))   # no other side: as it is
    assert np.array_equal(with_echo(clean, np.zeros_like(clean), np.random.default_rng(0)), clean)   # a silent agent has no echo
    assert echoed[0]["input_features"].shape == (80, 800) and int(echoed[0]["floor"]) == int(plain[0]["floor"])


def test_the_exported_echo_output_puts_the_networks_cutoff_at_one_half():
    from model.export import Exported
    from model.network import N_FRAMES, N_MELS, CuewiseNet
    torch.manual_seed(0)
    model, echo = CuewiseNet(), EchoNet().state_dict()
    caller, agent = torch.randn(3, N_MELS, N_FRAMES), torch.randn(3, N_MELS, N_FRAMES)
    with torch.no_grad():
        raw = Exported(model, echo=echo)(caller, agent)[-1]
        shifted = Exported(model, echo=echo, echo_cutoff=0.9)(caller, agent)[-1]
    logit = lambda p: torch.log(p / (1 - p))
    assert torch.allclose(logit(shifted), logit(raw) - logit(torch.tensor(0.9)), atol=1e-4)   # a raw 0.9 comes out as 0.5
    import pytest
    with pytest.raises(ValueError):
        Exported(model, echo=echo, echo_cutoff=1.0)
