"""Evaluation metrics. The headline number for end-of-turn is the false cut-off rate: the share of mid-turn
pauses (the caller was not finished) on which the model would have ended the turn, at a threshold chosen to
keep the miss rate on true turn ends fixed."""
from __future__ import annotations

import numpy as np


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    positives, negatives = labels.sum(), (~labels).sum()
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for value in np.unique(scores):  # average ranks for ties
        tie = scores == value
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def cutoff_at_recall(scores: np.ndarray, labels: np.ndarray, recall: float = 0.9) -> dict:
    """Threshold that catches `recall` of true turn ends, and the false cut-off rate it causes."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    if labels.sum() == 0 or (~labels).sum() == 0:
        return {"threshold": None, "false_cutoff_rate": None}
    threshold = float(np.quantile(scores[labels], 1 - recall))
    return {"threshold": threshold, "false_cutoff_rate": float((scores[~labels] >= threshold).mean())}


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15) -> float | None:
    probabilities, labels = np.asarray(probabilities, float), np.asarray(labels, float)
    if len(labels) == 0:
        return None
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(probabilities, edges) - 1, 0, bins - 1)
    error = 0.0
    for b in range(bins):
        members = index == b
        if members.any():
            error += members.mean() * abs(probabilities[members].mean() - labels[members].mean())
    return float(error)


def binary_report(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    keep = ~np.isnan(labels)
    p, y = probabilities[keep], labels[keep]
    return {"n": int(keep.sum()), "auroc": auroc(p, y), "ece": expected_calibration_error(p, y),
            "accuracy@0.5": float(((p >= 0.5) == (y >= 0.5)).mean()) if len(y) else None,
            **cutoff_at_recall(p, y, 0.9)}
