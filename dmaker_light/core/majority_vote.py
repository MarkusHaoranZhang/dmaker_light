"""Majority voting baseline.

Each agent emits its argmax-singleton vote; the class with the most votes wins.
Ties broken by sum of pignistic probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .bpa import BPA


def majority_vote(bpas: Sequence[BPA]) -> np.ndarray:
    n_classes = bpas[0].n_classes
    votes = np.zeros(n_classes, dtype=np.float64)
    pig_sum = np.zeros(n_classes, dtype=np.float64)
    for b in bpas:
        pig = b.pignistic()
        pig_sum += pig
        votes[int(np.argmax(pig))] += 1
    # Tie-breaking via pignistic sum
    return votes + 1e-6 * pig_sum
