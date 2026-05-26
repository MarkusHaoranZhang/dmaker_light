"""Evaluation metrics for distributed inference.

Decision quality:
    - accuracy
    - macro F1
    - Brier score
    - log-likelihood

Interpretability (D-MAKER's contribution):
    - Weight-Reliability Separation
        Spearman rank correlation between estimated and ground-truth
        per-agent reliabilities.
    - Conflict Traceability
        Fraction of trials in which the intentionally corrupted agent is
        correctly assigned the lowest reliability among all agents.
    - Reasoning Path Length
        Number of iterations until the mass distribution stabilizes
        below tolerance.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import spearmanr

EPS = 1e-12


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp == 0 and fp == 0 and fn == 0:
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        if prec + rec == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else 0.0


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass Brier score.

    Parameters
    ----------
    y_true : (N,) integer labels
    probs  : (N, n_classes) predicted probabilities
    """
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes)[y_true]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def log_likelihood(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Mean log-likelihood of the true class."""
    rows = np.arange(len(y_true))
    p = np.maximum(probs[rows, y_true], EPS)
    return float(np.log(p).mean())


# ---------------------------------------------------------------------------- #
# Interpretability metrics (paper Section 5.1.3)
# ---------------------------------------------------------------------------- #
def weight_reliability_separation(
    estimated: np.ndarray, ground_truth: np.ndarray
) -> float:
    """Spearman rank correlation between estimated and true reliabilities.

    Parameters
    ----------
    estimated : (n_trials, L) per-agent reliability estimates produced by the
        method (averaged over time within a trial).
    ground_truth : (n_trials, L) true sensor qualities.

    Returns
    -------
    float in [-1, 1].  Higher is better.
    """
    if estimated.shape != ground_truth.shape:
        raise ValueError("Shape mismatch")
    rhos = []
    for t in range(estimated.shape[0]):
        # Need variation in both vectors; otherwise Spearman is undefined.
        if np.std(estimated[t]) < 1e-9 or np.std(ground_truth[t]) < 1e-9:
            continue
        rho, _ = spearmanr(estimated[t], ground_truth[t])
        if not np.isnan(rho):
            rhos.append(float(rho))
    return float(np.mean(rhos)) if rhos else 0.0


def conflict_traceability(
    estimated: np.ndarray,
    corrupted_agents: Sequence[int],
) -> float:
    """Fraction of trials in which a corrupted agent has the lowest reliability.

    Parameters
    ----------
    estimated : (n_trials, L) reliability estimates.
    corrupted_agents : list of agent indices that are *intentionally* corrupted.

    A trial counts as a success if argmin(estimated[t]) is in corrupted_agents.
    """
    if not len(corrupted_agents):
        return 0.0
    successes = 0
    for t in range(estimated.shape[0]):
        if int(np.argmin(estimated[t])) in corrupted_agents:
            successes += 1
    return successes / estimated.shape[0]


def reasoning_path_length(iterations: Sequence[int]) -> float:
    """Average iterations to convergence across trials."""
    return float(np.mean(iterations))
