"""The offline timer and the console must make identical incumbent decisions."""
from dataclasses import replace
import numpy as np
import pytest

from cuewise.cue import Cue, decide, reply_after_ms
from cuewise.policy import Policy
from examples.mic_console.console_session import ConsoleSession
from turn_packets import predict, READS, EARLY, tick
from turn_release import schedule

POLICY = Policy(end_of_turn_threshold=.81, silence_slope=3., reply_timeout_ms=1500, max_hold_ms=1500)
LIMITS = (.5,.7,.7)


@pytest.mark.parametrize("reads", [READS, EARLY])
@pytest.mark.parametrize("policy", [POLICY, replace(POLICY, max_hold_ms=0)])
def test_predictions_match_console_at_packet_boundaries(reads, policy):
    rng = np.random.default_rng(4)

    class Engine:
        def __init__(self):
            self.policy = policy

        def predict(self, mic, silence_ms, **kwargs):
            p, q, _ = values[silence_ms]
            probs = dict(end_of_turn=p, will_continue=q)
            return Cue(action=decide(probs, policy, False, silence_ms),
                       reply_after_ms=reply_after_ms(probs, policy))

    for _ in range(100):
        values = {tick(ms,32):(*rng.uniform(size=2), [0,0,0]) for ms in reads}
        session = ConsoleSession(Engine(), NoneDetector(), reads)
        session.pause = dict(ended=0, reads=list(reads), deadline=None, replied=False)
        for t in range(96, 1505, 32):
            if any(event["type"]=="reply" for event in session._pause(t)):
                break
        assert session.pause["replied"]
        assert predict(values.get, policy, np.inf, None, reads) == t


class NoneDetector:
    def reset(self):
        pass


def test_no_later_inference_after_resumption():
    calls = []
    def model(now):
        calls.append(now)
        return .01, .9, [1.,1.,1.]
    assert predict(model, POLICY, .512, LIMITS) == 1504
    assert calls == [224]


def test_decision_on_next_packet_never_reads_after_the_deadline():
    def model(now):
        return .01, .9, [1.,1.,1.]
    assert predict(model, POLICY, 2., LIMITS) == 512
    assert predict(model, POLICY, 2., LIMITS, EARLY) == 480
    assert predict(model, POLICY, 2., None) == 1504


def test_screen_is_equivalent_to_the_host_rule_on_an_ideal_clock():
    rng = np.random.default_rng(0)
    probs = rng.uniform(size=(500,4,2))
    scores = rng.uniform(size=(500,4,2))
    times = schedule(probs,scores,[LIMITS])[:,0]
    for p, q, at in zip(probs,scores,times,strict=True):
        def read(now):
            j = READS.index(now)
            return *p[j], [q[j,0]-q[j,1]]*3
        assert predict(read, POLICY, np.inf, LIMITS, packet=1) == at

