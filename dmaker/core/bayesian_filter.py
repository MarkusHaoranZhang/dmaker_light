"""Consensus-based distributed Bayesian filter (baseline).

Reference:
    Olfati-Saber, "Distributed Kalman Filtering for Sensor Networks", CDC 2007.

Adapted to discrete classification:
    * Each agent converts its BPA to a Dirichlet pseudo-count vector by mass
      redistribution onto singletons (uniform split of non-singleton mass).
    * Agents run average consensus on the log of normalized counts (which is
      the conditionally-independent log-likelihood under the standard
      assumption that observations are independent given the true state).
    * Final posterior is softmax of the consensus log-vector.

This baseline is given posterior probabilities rather than point estimates,
matching the paper's description.  It does not distinguish enduring sensor
quality from momentary reliability and assumes conditional independence.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .bpa import BPA, EPS, num_subsets, subset_size


def _bpa_to_singleton(bpa: BPA) -> np.ndarray:
    """Pignistic projection: redistribute non-singleton mass uniformly."""
    return bpa.pignistic()


def bayesian_consensus(
    bpas: Sequence[BPA],
    adjacency: np.ndarray,
    process_noise: float = 0.1,
    max_iters: int = 200,
    epsilon: float = 1e-3,
) -> List[np.ndarray]:
    """Average-consensus filter on log-likelihoods.

    Parameters
    ----------
    bpas : sequence of BPA
    adjacency : (L, L) 0/1 with zero diagonal
    process_noise : float
        Scalar smoothing parameter (added to log-likelihoods before consensus).
    max_iters : int
    epsilon : float

    Returns
    -------
    list of np.ndarray, length L
        Posterior probabilities per agent, one row of length n_classes.
    """
    L = len(bpas)
    n_classes = bpas[0].n_classes

    # Convert each BPA to log-likelihood via pignistic projection, with
    # additive process_noise smoothing to avoid log(0).
    logL = np.zeros((L, n_classes), dtype=np.float64)
    for i, b in enumerate(bpas):
        p = _bpa_to_singleton(b)
        p = (1.0 - process_noise) * p + process_noise / n_classes
        logL[i] = np.log(np.maximum(p, EPS))

    # Metropolis-Hastings doubly-stochastic mixing matrix
    deg = adjacency.sum(axis=1).astype(np.float64)
    W = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        for j in range(L):
            if i == j:
                continue
            if adjacency[i, j]:
                W[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))
        W[i, i] = 1.0 - W[i, :].sum()

    state = logL.copy()
    for _ in range(max_iters):
        new_state = W @ state
        if np.abs(new_state - state).max() < epsilon:
            state = new_state
            break
        state = new_state

    # Softmax to get posterior
    state -= state.max(axis=1, keepdims=True)
    posterior = np.exp(state)
    posterior /= posterior.sum(axis=1, keepdims=True)
    return [posterior[i] for i in range(L)]
