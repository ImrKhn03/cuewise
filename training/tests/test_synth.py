"""Tests for the synthetic dialogue stub: timeline sanity, labels, cost arithmetic."""
import random

import pytest

import labels as L
import synth_dialogues as S


def build(seed=0, **cfg):
    rng = random.Random(seed)
    script = S.TemplateScriptWriter().write(S.SCENARIOS[0], rng)
    return script, S.plan_timeline(script, rng, S.TimingConfig(**cfg))


def test_words_are_ordered_and_positive():
    _, tl = build()
    for ws in tl.words.values():
        assert all(w.end >= w.start >= 0 for w in ws)
        assert all(a.start <= b.start for a, b in zip(ws, ws[1:]))


def test_scripted_hold_pause_survives_into_labels():
    rng = random.Random(1)
    script = S.Script("t", [
        S.Turn(S.AGENT, [S.Chunk("How can I help you today?")]),
        S.Turn(S.CALLER, [S.Chunk("My number is", 700), S.Chunk("four two nine")]),
        S.Turn(S.AGENT, [S.Chunk("Thanks, one moment please.")]),
    ])
    tl = S.plan_timeline(script, rng, S.TimingConfig(pause_jitter=0.0, echo_p=0.0, overlap_switch_p=0.0))
    rows = [r for r in S.label_timeline(tl, "x") if r["event"] == "pause"]
    hold, eot = rows[0], rows[1]
    assert hold["pause_s"] == pytest.approx(0.7, abs=1e-3)
    assert hold["will_continue"] and not hold["end_of_turn"]
    assert eot["end_of_turn"] and not eot["will_continue"]


def test_barge_in_cuts_the_agent_and_is_labelled():
    rng = random.Random(2)
    script = S.Script("t", [
        S.Turn(S.AGENT, [S.Chunk("Let me read you the full terms and conditions of this policy now")],
               caller_barges_in=True),
        S.Turn(S.CALLER, [S.Chunk("Sorry, I just need to know the renewal date please")]),
    ])
    tl = S.plan_timeline(script, rng, S.TimingConfig(echo_p=0.0))
    caller_start = tl.words[S.CALLER][0].start
    assert tl.words[S.AGENT][-1].end < tl.words[S.CALLER][-1].end
    assert tl.words[S.AGENT][-1].end > caller_start  # genuine overlap
    classes = [r["overlap_class"] for r in S.label_timeline(tl, "x") if r["event"] == "overlap"]
    assert classes == ["barge_in"]


def test_echo_events_only_when_caller_is_silent():
    _, tl = build(seed=3, echo_p=1.0)
    rows = S.label_timeline(tl, "x")
    caller = L.build_spurts(S.CALLER, tl.words[S.CALLER])
    echoes = [r for r in rows if r["overlap_class"] == "echo"]
    assert echoes
    for r in echoes:
        onset = r["echo"]["start"]
        assert not any(s.start < onset + L.OVERLAP_DECISION_S and s.end > onset for s in caller)


def test_labels_reference_causal_windows():
    _, tl = build(seed=4)
    for r in S.label_timeline(tl, "x"):
        assert r["audio_end"] == r["decision_time"]
        assert r["audio_end"] - r["audio_start"] <= L.CONTEXT_S + 1e-9


def test_cost_estimate_arithmetic():
    est = S.estimate_cost(50)
    assert est["dialogues"] == 1000
    assert est["spoken_words"] == 360_000
    opus = est["llm_usd"]["claude-opus-5-5"]
    assert opus["batch"] == pytest.approx(opus["standard"] / 2, abs=0.01)
    assert est["tts_usd"]["OpenAI tts-1"] == pytest.approx(est["tts_characters"] * 15 / 1e6, abs=0.01)


def test_claude_writer_is_disabled():
    with pytest.raises(NotImplementedError):
        S.ClaudeScriptWriter().write("x", random.Random(0))
