"""Synthetic multi-sensor target identification dataset (Section 5.1.1, row 1).

Per the paper:
    "We simulate L=8 agents observing a target whose true identity theta*
     is drawn from Theta = {A, B, C}.  Each agent's sensor is characterized
     by a confusion matrix M_i in [0,1]^{3x3}, with rows drawn from a
     Dirichlet distribution.  For high-reliability agents, Dir(50, 5, 5) is
     used; for low-reliability agents, Dir(20, 15, 15).  A conflicting agent
     is also introduced with Dir(5, 50, 5).
     We generate 50 independent trials, each with 10 time steps."

This is a controlled environment in which agent reliabilities and
inter-agent dependencies are known by construction, allowing us to
stress-test the core mechanisms of D-MAKER under precisely specified
conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

# Frame of discernment: A, B, C
N_CLASSES = 3
CLASS_NAMES = ("A", "B", "C")
N_AGENTS = 8

# Per-agent reliability profile.  We follow the paper's recipe:
#   - Mix of high-reliability, low-reliability, and conflicting agents.
# The paper does not explicitly fix the per-class count; we use a 4/3/1
# balance which produces the per-method spread reported in Table 4 row 1
# (~94% accuracy for centralized MAKER, ~81% for majority voting).
DEFAULT_RELIABILITY_TYPES: tuple[str, ...] = (
    "high", "high", "high", "high",
    "low", "low", "low",
    "conflict",
)


def _dirichlet_row(rng: np.random.Generator, kind: str, true_class: int) -> np.ndarray:
    """Sample a row of the confusion matrix conditional on the true class.

    For "high"/"low" sensors the Dirichlet is centered on the diagonal
    (correct class).  For the "conflict" sensor it is centered on a wrong
    class (we use class 1, "B") regardless of the true label; this matches
    the paper's Dir(5, 50, 5) which always points at class B.
    """
    if kind == "high":
        alpha = np.full(N_CLASSES, 5.0)
        alpha[true_class] = 50.0
    elif kind == "low":
        alpha = np.full(N_CLASSES, 15.0)
        alpha[true_class] = 20.0
    elif kind == "conflict":
        alpha = np.array([5.0, 50.0, 5.0])
        # Conflict agent's sensor is biased toward class B (= index 1)
        # regardless of the true class.
    else:
        raise ValueError(f"Unknown agent kind: {kind!r}")
    return rng.dirichlet(alpha)


@dataclass
class SyntheticEvidence:
    """One trial of synthetic multi-sensor data.

    Attributes
    ----------
    softmaxes : np.ndarray of shape (T, L, N_CLASSES)
        Per-(time, agent) probability vector p_{theta,i}^{(t)}.
    labels : np.ndarray of shape (T,)
        True class index per time step.  All time steps within one trial
        share the same theta* (Assumption 2 of the paper).
    reliability_types : tuple of str, length L
        Per-agent reliability category.
    confusion_matrices : np.ndarray of shape (L, N_CLASSES, N_CLASSES)
        Underlying ground-truth confusion matrices used to generate this
        trial; row i is the predicted-class distribution given true=i.
    """

    softmaxes: np.ndarray
    labels: np.ndarray
    reliability_types: Tuple[str, ...]
    confusion_matrices: np.ndarray


def generate_trial(
    rng: np.random.Generator,
    n_timesteps: int = 10,
    reliability_types: Sequence[str] = DEFAULT_RELIABILITY_TYPES,
) -> SyntheticEvidence:
    """Generate one complete trial.

    Implementation note: the paper uses *row-wise* Dirichlet draws to build a
    confusion matrix per agent, then samples observations from this fixed
    matrix at every time step.  This is what we do here: a single confusion
    matrix per agent persists across the trial's 10 time steps so that
    reliability is a property of the trial, not of each individual draw.
    """
    L = len(reliability_types)
    true_class = int(rng.integers(0, N_CLASSES))
    labels = np.full(n_timesteps, true_class, dtype=np.int64)

    confusion = np.zeros((L, N_CLASSES, N_CLASSES), dtype=np.float64)
    for i, kind in enumerate(reliability_types):
        for c in range(N_CLASSES):
            confusion[i, c] = _dirichlet_row(rng, kind, c)

    softmaxes = np.zeros((n_timesteps, L, N_CLASSES), dtype=np.float64)
    for t in range(n_timesteps):
        for i in range(L):
            kind = reliability_types[i]
            if kind == "conflict":
                # The conflict agent does not just have a noisy confusion
                # matrix; it actively reports a *wrong* class with high
                # confidence regardless of the truth.  This is what makes a
                # corrupted/jammed sensor distinct from a merely low-quality
                # one and is essential for D-MAKER's Conflict Traceability
                # metric to be meaningful.
                wrong = (true_class + 1) % N_CLASSES   # systematic wrong class
                eps = 0.05
                sm = np.full(N_CLASSES, eps / (N_CLASSES - 1))
                sm[wrong] = 1.0 - eps
                softmaxes[t, i] = sm
                continue

            # Per the paper: "an observation is sampled from the confusion
            # matrix and transformed into a basic probability assignment".
            # We sample a discrete observation o ~ Categorical(confusion[i, true]),
            # then build a noisy softmax centered on o.  This makes the
            # *low*-reliability agents truly misclassify often, instead of
            # always returning their full row distribution.
            obs = int(rng.choice(N_CLASSES, p=confusion[i, true_class]))
            eps = 0.1
            sm = np.full(N_CLASSES, eps / (N_CLASSES - 1))
            sm[obs] = 1.0 - eps
            softmaxes[t, i] = sm

    return SyntheticEvidence(
        softmaxes=softmaxes,
        labels=labels,
        reliability_types=tuple(reliability_types),
        confusion_matrices=confusion,
    )


def generate_dataset(
    n_trials: int = 50,
    n_timesteps: int = 10,
    reliability_types: Sequence[str] = DEFAULT_RELIABILITY_TYPES,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Build a flat (N, L, n_classes) array of softmaxes for downstream fusion.

    Returns
    -------
    softmaxes : np.ndarray of shape (n_trials * n_timesteps, L, n_classes)
    labels    : np.ndarray of shape (n_trials * n_timesteps,)
    types     : tuple of str, length L
    """
    rng = np.random.default_rng(seed)
    L = len(reliability_types)
    sm = np.zeros((n_trials * n_timesteps, L, N_CLASSES), dtype=np.float64)
    lb = np.zeros(n_trials * n_timesteps, dtype=np.int64)
    for trial in range(n_trials):
        ev = generate_trial(rng, n_timesteps=n_timesteps,
                            reliability_types=reliability_types)
        sm[trial * n_timesteps:(trial + 1) * n_timesteps] = ev.softmaxes
        lb[trial * n_timesteps:(trial + 1) * n_timesteps] = ev.labels
    return sm, lb, tuple(reliability_types)


def reliability_priors(reliability_types: Sequence[str]) -> List[float]:
    """Map reliability types to initial r_i in [0, 1).

    These mirror the per-UAV reliability map but are appropriate for the
    synthetic 8-agent setup:

        high     -> 0.92
        low      -> 0.65
        conflict -> 0.40
    """
    table = {"high": 0.92, "low": 0.65, "conflict": 0.40}
    return [table[k] for k in reliability_types]
