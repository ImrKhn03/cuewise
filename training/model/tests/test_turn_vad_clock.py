import numpy as np
import turn_vad_clock as V


def test_each_detection_can_match_at_most_one_label_and_tolerance_is_fixed():
    assert V.match([1000, 1200, 1900], [1050, 2151]) == {0:0}
    assert V.match([1000], [1250]) == {0:0}


def test_scoring_separates_missing_early_and_false_replies():
    rows = [dict(decision_time=t, pause_s=.7, end_of_turn=t!=4) for t in range(1,6)]
    events = [(1000,[1350]*4), (3000,[3700]*4), (4000,[4450]*4),
              (4755,[4979]*4), (6500,[7000]*4)]
    result = V.evaluate(rows, events)
    assert result["matched"] == 4
    for key in V.KEYS:
        r = result[key]
        assert r["missed"] == 2 and r["early"] == 1
        assert r["cuts"] == 1 and r["valid"] == 1 and r["by_500"] == 1
        assert r["unmatched_replies"] == 1
        assert r["valid"] + r["missed"] + r["early"] == result["ends"]


def test_live_stream_sees_each_packet_once_and_rearms_on_resumption():
    class Script:
        i = 0

        def live(self, detector):
            assert detector == "adaptive"
            return self

        def push(self, pcm):
            self.i += 1
            assert len(pcm) == 1024
            return [dict(at_ms=self.i*32, silence_ms=96,
                         event={4:"speech_end",16:"speech_start",25:"speech_end"}.get(self.i))]

    engine = Script()
    result = list(V.detect(engine, np.zeros(40*512, dtype="<i2")))
    assert engine.i == 40
    assert result == [(32,512),(704,1281)]

