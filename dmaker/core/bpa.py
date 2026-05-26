"""Basic Probability Assignment (BPA) data structure and powerset utilities.

A BPA over the frame of discernment Theta = {theta_1, ..., theta_N} assigns a
non-negative mass to every subset of Theta (i.e. every element of the powerset
2^Theta), with the masses summing to one.

We encode subsets as bitmasks (Python int) for O(1) intersection / union and
compact array indexing.  Index ``s`` ranges over 0 .. 2**N - 1 where bit ``k``
of ``s`` indicates whether ``theta_{k+1}`` is contained in the subset.

The empty set has index 0; the full frame Theta has index ``2**N - 1`` and is
referred to throughout the paper as ``2^Theta``-residual support.

References
----------
Yang & Xu, "Maximum Likelihood Evidential Reasoning", AIJ 2025.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np

EPS = 1e-12


def num_subsets(n_classes: int) -> int:
    """Return ``2**n_classes`` (size of the powerset, including empty set)."""
    return 1 << n_classes


def all_subsets(n_classes: int) -> List[int]:
    """All powerset bitmasks 0..2^N-1 (index 0 is the empty set)."""
    return list(range(num_subsets(n_classes)))


def subset_size(mask: int) -> int:
    """Cardinality of the subset encoded by ``mask``."""
    return bin(mask).count("1")


def singleton_mask(class_idx: int) -> int:
    """Bitmask for the singleton {theta_{class_idx+1}}."""
    return 1 << class_idx


def full_frame_mask(n_classes: int) -> int:
    """Bitmask for Theta itself (used as the residual / 2^Theta slot)."""
    return num_subsets(n_classes) - 1


@dataclass
class BPA:
    """Mass function on 2^Theta.

    ``mass`` is a 1-D numpy array of length ``2**n_classes``.  ``mass[s]`` is
    the probability mass assigned to the subset whose bitmask is ``s``.

    Convention: ``mass[0]`` corresponds to the empty set and is 0 for a proper
    BPA.  Some intermediate combination results may temporarily place mass on
    the empty set (conflict mass); we always renormalize before exposing a
    BPA externally.
    """

    n_classes: int
    mass: np.ndarray

    # ------------------------------------------------------------------ #
    # Constructors
    # ------------------------------------------------------------------ #
    @classmethod
    def zeros(cls, n_classes: int) -> "BPA":
        return cls(n_classes, np.zeros(num_subsets(n_classes), dtype=np.float64))

    @classmethod
    def vacuous(cls, n_classes: int) -> "BPA":
        """All mass on Theta (the 'I don't know' BPA)."""
        m = np.zeros(num_subsets(n_classes), dtype=np.float64)
        m[full_frame_mask(n_classes)] = 1.0
        return cls(n_classes, m)

    @classmethod
    def from_singleton_probs(
        cls, probs: Sequence[float], theta_mass: float = 0.0
    ) -> "BPA":
        """Construct a BPA whose mass is concentrated on singletons + Theta.

        ``probs[k]`` is the mass on the singleton ``{theta_{k+1}}``.  ``theta_mass``
        is the residual mass on Theta.  The total must sum to 1.
        """
        probs = np.asarray(probs, dtype=np.float64)
        n_classes = len(probs)
        m = np.zeros(num_subsets(n_classes), dtype=np.float64)
        for k in range(n_classes):
            m[singleton_mask(k)] = probs[k]
        m[full_frame_mask(n_classes)] = theta_mass
        total = m.sum()
        if total <= 0:
            raise ValueError("Empty BPA")
        m /= total
        return cls(n_classes, m)

    # ------------------------------------------------------------------ #
    # Validation / normalization
    # ------------------------------------------------------------------ #
    def is_valid(self, atol: float = 1e-6) -> bool:
        return (
            np.all(self.mass >= -atol)
            and abs(self.mass.sum() - 1.0) < atol
            and self.mass[0] < atol  # no mass on empty set
        )

    def normalized(self) -> "BPA":
        """Return a copy with negative entries clipped and mass renormalized,
        excluding any mass that fell on the empty set (conflict)."""
        m = np.maximum(self.mass, 0.0)
        m[0] = 0.0
        s = m.sum()
        if s <= EPS:
            # Fall back to vacuous if the BPA collapsed
            return BPA.vacuous(self.n_classes)
        return BPA(self.n_classes, m / s)

    # ------------------------------------------------------------------ #
    # Projection to system output space (SOPS)
    # ------------------------------------------------------------------ #
    def pignistic(self) -> np.ndarray:
        """Smets' pignistic probability over singletons.

        For each subset A with mass m(A), distribute m(A)/|A| to every
        singleton in A.  Yields a probability distribution over the
        n_classes singletons suitable for argmax decisions.
        """
        bet = np.zeros(self.n_classes, dtype=np.float64)
        for s in range(1, num_subsets(self.n_classes)):
            ms = self.mass[s]
            if ms == 0:
                continue
            sz = subset_size(s)
            for k in range(self.n_classes):
                if s & (1 << k):
                    bet[k] += ms / sz
        total = bet.sum()
        if total > 0:
            bet /= total
        return bet

    def sops_triplet(self, class_idx: int) -> tuple[float, float, float]:
        """Project to the SOPS triplet (p_T, p_F, p_U) for the singleton
        proposition theta = {theta_{class_idx+1}}, following Eq. (15) of
        the paper.

        p_T = m(theta)
        p_F = sum of m(C) over all C disjoint from theta
        p_U = 1 - p_T - p_F   (mass on subsets that contain theta but are
                              strictly larger, i.e. ambiguous support)
        """
        theta = singleton_mask(class_idx)
        p_t = self.mass[theta]
        p_f = 0.0
        for c in range(num_subsets(self.n_classes)):
            if c == 0:
                continue
            if (c & theta) == 0:  # disjoint
                p_f += self.mass[c]
        p_u = max(0.0, 1.0 - p_t - p_f)
        return float(p_t), float(p_f), float(p_u)

    # ------------------------------------------------------------------ #
    # Convenience
    # ------------------------------------------------------------------ #
    def copy(self) -> "BPA":
        return BPA(self.n_classes, self.mass.copy())

    def __repr__(self) -> str:  # pragma: no cover - debug only
        items = []
        for s in range(num_subsets(self.n_classes)):
            if self.mass[s] > 1e-4:
                if s == 0:
                    label = "(emptyset)"
                elif s == full_frame_mask(self.n_classes):
                    label = "Theta"
                else:
                    members = [
                        f"t{k+1}" for k in range(self.n_classes) if s & (1 << k)
                    ]
                    label = "{" + ",".join(members) + "}"
                items.append(f"{label}={self.mass[s]:.3f}")
        return "BPA(" + ", ".join(items) + ")"


def intersection_table(n_classes: int) -> np.ndarray:
    """Precompute the intersection bitmask of every (A, B) pair.

    Returns an array of shape (2^N, 2^N) of int.  ``table[a, b] = a & b``.
    Used to vectorize the conjunctive combination inner loop.
    """
    s = num_subsets(n_classes)
    a = np.arange(s, dtype=np.int64)[:, None]
    b = np.arange(s, dtype=np.int64)[None, :]
    return a & b
