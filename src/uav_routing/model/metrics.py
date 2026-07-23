"""Classification + calibration metrics (no sklearn dependency).

Covers the model-quality story for a probabilistic classifier:
- ROC AUC (ranking quality, threshold-free)
- Brier score (squared error of probabilities)
- Expected Calibration Error (are the probabilities meaningful?)
"""

from __future__ import annotations

import numpy as np


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via the rank-sum (Mann-Whitney U) identity.

    Returns 0.5 when only one class is present (AUC undefined).
    """
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)

    # Average ranks over tied scores so ties contribute 0.5.
    _assign_tie_averaged_ranks(scores, order, ranks)

    rank_sum_pos = ranks[labels].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _assign_tie_averaged_ranks(scores: np.ndarray, order: np.ndarray, ranks: np.ndarray) -> None:
    """In-place: replace ranks of tied scores with their average rank."""
    sorted_scores = scores[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1


def brier_score(labels: np.ndarray, probs: np.ndarray) -> float:
    """Mean squared error between predicted probabilities and outcomes."""
    return float(np.mean((probs - labels) ** 2))


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error over equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(probs)
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        confidence = float(probs[mask].mean())
        accuracy = float(labels[mask].mean())
        ece += (count / total) * abs(confidence - accuracy)
    return ece
