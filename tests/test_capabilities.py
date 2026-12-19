from types import SimpleNamespace

import numpy as np
import pytest

from cuewise import Cue, Policy


def test_recorded_gates_use_per_language_recall_and_separate_reference(tmp_path):
    sf = pytest.importorskip("soundfile")
    from eval.capabilities import evaluate, failures
    for name in ("caller", "agent"):
        sf.write(tmp_path / f"{name}.wav", np.zeros(16000), 16000)
    model = SimpleNamespace(policy=Policy(), predict=lambda x, **kw: Cue(language="eng", echo=0.9))
    row = dict(audio_path="caller.wav", agent_path="agent.wav", audio_start=0., audio_end=1., session="a",
               labels={"language": "hin", "echo": True}, split="val", synthetic=False)
    scores = evaluate(model, [row], tmp_path)
    assert scores["echo.recall"]["value"] == 1
    assert failures(scores, {"language.hin.recall": {"min": .8}, "echo.recall": {"min": .5},
                             "missing": {"min": .9}}) == ["language.hin.recall", "missing"]
    with pytest.raises(ValueError, match="reference"):
        evaluate(model, [dict(row, agent_path=None)], tmp_path)
    with pytest.raises(ValueError, match="real validation"):
        evaluate(model, [dict(row, synthetic=True)], tmp_path)
