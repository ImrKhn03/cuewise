import json

import numpy as np
import soundfile as sf
import torch

from model.teach import agreement, relabel, teach

PAUSE = {"id": "p", "event": "pause", "end_of_turn": True, "will_continue": False, "overlap_class": None}
OVERLAP = {"id": "o", "event": "overlap", "end_of_turn": None, "will_continue": None, "overlap_class": "backchannel"}


class LoudIsDone:
    """Stands in for an outside model: says a turn has ended when the clip is loud."""
    prepare = staticmethod(lambda audio: np.array([np.abs(audio).mean()], np.float32))

    def answer(self, inputs: torch.Tensor) -> dict[str, np.ndarray]:
        loud = (inputs[:, 0] > 0.1).float().numpy()
        return {"end_of_turn": 0.9 * loud + 0.05, "floor": np.stack([1 - loud, loud, 0 * loud], -1)}


def test_relabel_replaces_only_the_labels_the_event_carries():
    pause = relabel(PAUSE, {"end_of_turn": 0.23456, "will_continue": 0.9, "floor": [0.1, 0.8, 0.1]}, "t")
    assert pause["end_of_turn"] == 0.2346 and pause["will_continue"] == 0.9 and pause["overlap_class"] is None
    overlap = relabel(OVERLAP, {"end_of_turn": 0.2, "will_continue": 0.9, "floor": [0.1, 0.8, 0.1]}, "t")
    assert overlap["overlap_class"] == "barge_in" and overlap["end_of_turn"] is None and overlap["taught_by"] == "t"
    assert PAUSE["end_of_turn"] is True  # the source record is left alone


def test_relabel_skips_heads_the_teacher_does_not_answer():
    assert relabel(PAUSE, {"end_of_turn": 0.7}, "t")["will_continue"] is False


def test_agreement_scores_the_teacher_against_the_true_labels():
    records = [PAUSE, {**PAUSE, "end_of_turn": False}, OVERLAP]
    report = agreement(records, {"end_of_turn": np.array([0.9, 0.1, 0.5]),
                                 "floor": np.array([[0.2, 0.7, 0.1], [0.2, 0.7, 0.1], [0.8, 0.1, 0.1]])})
    assert report["end_of_turn"] == {"n": 2, "auroc": 1.0} and report["floor"] == {"n": 1, "accuracy": 1.0}
    assert "will_continue" not in report


def test_teach_writes_a_manifest_with_the_teachers_answers(tmp_path):
    data, manifest, out = tmp_path / "data", tmp_path / "manifests" / "calls", tmp_path / "manifests" / "taught"
    data.mkdir(); manifest.mkdir(parents=True)
    sf.write(data / "loud.wav", np.full(16_000, 0.5, np.float32), 16_000)
    sf.write(data / "quiet.wav", np.full(16_000, 0.01, np.float32), 16_000)
    window = {"audio_start": 0.0, "audio_end": 1.0}
    rows = [{**PAUSE, "audio_path": "loud.wav", **window, "end_of_turn": False},
            {**PAUSE, "id": "q", "audio_path": "quiet.wav", **window},
            {**OVERLAP, "audio_path": "loud.wav", **window}]
    (manifest / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (manifest / "val.jsonl").write_text(json.dumps(rows[0]) + "\n")

    summary = teach(LoudIsDone(), "loud-is-done", manifest, data, out, batch=2)

    taught = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    assert [r["end_of_turn"] for r in taught] == [0.95, 0.05, None]  # the teacher's answers, not the true labels
    assert [r["will_continue"] for r in taught] == [False, False, None]  # a head the teacher does not answer is kept
    assert taught[2]["overlap_class"] == "barge_in"
    assert (out / "val.jsonl").read_text() == (manifest / "val.jsonl").read_text()  # the truth, for measuring
    assert summary["examples"] == 3 and summary["heads"] == ["end_of_turn", "floor"]
    assert summary["agreement_with_true_labels"]["end_of_turn"] == {"n": 2, "auroc": 0.0}  # this teacher is wrong
