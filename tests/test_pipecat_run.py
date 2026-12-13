import asyncio
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("pipecat_run", Path(__file__).parent.parent / "eval" / "pipecat_run.py")
pipecat_run = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pipecat_run   # dataclasses look their module up by name
spec.loader.exec_module(pipecat_run)
Stop = pipecat_run.Stop

SPANS = [{"start": 2.0, "end": 2.6, "label": "hold"}, {"start": 5.0, "end": 5.4, "label": "hold"}, {"start": 8.0, "end": 12.0, "label": "eot"}]


def test_a_stop_belongs_to_the_silence_it_follows_and_only_the_first_one_counts():
    rows, outside = pipecat_run.score(SPANS, [Stop(2.3, "model"), Stop(2.5, "silence"), Stop(8.9, "silence")])
    assert outside == 0
    assert [r["replied"] for r in rows] == [True, False, True]
    assert rows[0]["after_s"] == pytest.approx(0.3) and rows[0]["by"] == "model"
    assert rows[2]["after_s"] == pytest.approx(0.9) and rows[2]["by"] == "silence" and rows[2]["length_s"] == 4.0


def test_a_reply_just_after_the_caller_resumed_is_a_cut_in_and_a_later_one_is_outside_every_silence():
    rows, outside = pipecat_run.score(SPANS, [Stop(2.6 + pipecat_run.SLACK_S, "silence"), Stop(5.4 + pipecat_run.SLACK_S + 0.01, "silence"), Stop(1.0, "model")])
    assert [r["replied"] for r in rows] == [True, False, False]
    assert outside == 2                      # one after the second silence's slack, one before any silence


def test_the_summary_counts_cut_ins_over_mid_turn_silences_and_a_missed_turn_end_as_its_whole_silence():
    def rows(stream, stops):
        return [{**r, "stream": stream, "session": stream} for r in pipecat_run.score(SPANS, stops)[0]]

    both = rows("a", [Stop(2.3, "model"), Stop(8.5, "model")]) + rows("b", [])
    s = pipecat_run.summary(both)
    assert s["mid_turn_silences"] == 4 and s["cut_in_rate"] == 0.25
    assert s["turn_ends"] == 2 and s["mean_reply_s"] == pytest.approx((0.5 + 4.0) / 2) and s["turn_ends_never_replied"] == 0.5
    assert s["turns"] == 2 and s["turns_broken_rate"] == 0.5      # every stream is one turn here
    two_turns = [{**r, "stream": "call", "session": "call"} for r in pipecat_run.score(SPANS + [{"start": 20.0, "end": 22.0, "label": "eot"}], [])[0]]
    assert "turns_broken_rate" not in pipecat_run.summary(two_turns)


def test_differences_are_this_model_minus_the_base_with_an_interval_around_them():
    def rows(stops_by_stream):
        return [{**r, "stream": k, "session": k} for k, stops in stops_by_stream.items() for r in pipecat_run.score(SPANS, stops)[0]]

    base = rows({k: [Stop(2.3, "model"), Stop(8.4, "model")] for k in "abcdef"})
    ours = rows({k: [Stop(9.0, "model")] for k in "abcdef"})
    d = pipecat_run.differences(ours, base, resamples=50)
    assert d["cut_in_rate"] == pytest.approx(-0.5) and d["mean_reply_s"] == pytest.approx(0.6) and d["sessions"] == 6
    assert d["cut_in_rate_ci95"][0] <= d["cut_in_rate"] <= d["cut_in_rate_ci95"][1]
    assert d == pipecat_run.differences(ours, base, resamples=50)       # the same resamples every time


def test_audio_is_read_from_a_stretch_of_an_array_file(tmp_path):
    np.save(tmp_path / "all.npy", np.arange(100, dtype=np.int16))
    audio = pipecat_run.load_audio({"audio": "all.npy", "first": 10, "samples": 5}, tmp_path)
    assert audio.tolist() == [10, 11, 12, 13, 14] and audio.dtype == np.int16


class TestWithPipecat:
    """The stream is played to Pipecat's own stop strategy; the analyzer's answers and the detector's events are scripted."""

    @pytest.fixture
    def scripted(self, monkeypatch):
        pytest.importorskip("pipecat")
        from pipecat.audio.turn.smart_turn import base_smart_turn

        clock = pipecat_run.AudioClock()
        monkeypatch.setattr(base_smart_turn, "time", clock)

        class Scripted(base_smart_turn.BaseSmartTurn):
            def __init__(self, answers):
                super().__init__()
                self.answers, self.heard_seconds = list(answers), []

            def _predict_endpoint(self, audio_array):
                self.heard_seconds.append(len(audio_array) / 16000)
                return {"prediction": self.answers.pop(0), "probability": 0.5}

        def play(answers, events, seconds=8.0):
            analyzer = Scripted(answers)
            analyzer.set_sample_rate(16000)
            stops = asyncio.run(pipecat_run.run_stream(analyzer, np.zeros(int(16000 * seconds), np.int16), events, clock))
            return analyzer, stops

        return play

    def test_the_models_yes_at_a_pause_ends_the_turn_there_and_its_no_lets_the_caller_go_on(self, scripted):
        analyzer, stops = scripted([0, 1], {10: "start", 60: "stop", 100: "start", 150: "stop"})
        assert [s.by for s in stops] == ["model"]
        assert stops[0].at == pytest.approx(151 * 0.02, abs=0.01)             # the chunk the detector's "stopped" came with
        assert analyzer.heard_seconds[1] > analyzer.heard_seconds[0]          # the second read hears the whole turn so far

    def test_after_a_no_the_turn_ends_when_the_silence_reaches_pipecats_limit(self, scripted):
        _, stops = scripted([0], {10: "start", 60: "stop"})
        assert [s.by for s in stops] == ["silence"]
        assert stops[0].at == pytest.approx(60 * 0.02 + 3.0 + 0.02, abs=0.021)  # 3 s of silence counted from the "stopped"

    def test_speech_after_an_ended_turn_starts_a_new_one(self, scripted):
        analyzer, stops = scripted([1, 1], {10: "start", 60: "stop", 100: "start", 150: "stop"})
        assert [s.by for s in stops] == ["model", "model"]
        assert analyzer.heard_seconds[1] < analyzer.heard_seconds[0] + 1.0    # the new turn's read does not reach back into the old one
