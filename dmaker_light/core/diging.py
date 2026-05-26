"""DIGing: distributed gradient tracking for the consensus problem.

Reference:
    Nedic et al., "Achieving Geometric Convergence for Distributed Optimization
    Over Time-Varying Graphs", SIAM J. Optim., 2017.

Adapted to the inference setting: each agent has a local objective

    f_i(x) = (1/2) * || x - p_i ||^2

where p_i is its singleton-class probability vector (the pignistic projection
of its BPA, weighted by the agent's reliability if the unfair-advantage
variant is used).  The consensus minimum is the weighted average of p_i.

DIGing iterates:
    x_{k+1} = W * x_k - alpha * y_k
    y_{k+1} = W * y_k + grad f(x_{k+1}) - grad f(x_k)

We project x onto the probability simplex after each step.

This baseline is purely algebraic and has no notion of evidential weight or
reliability with probability semantics.  Per the paper, we give it the
"unfair advantage" of weighting local gradients by ground-truth reliabilities
when available.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of v onto the probability simplex."""
    n = v.shape[-1]
    u = np.sort(v, axis=-1)[..., ::-1]
    cssv = np.cumsum(u, axis=-1) - 1.0
    rho = (u - cssv / np.arange(1, n + 1)) > 0
    rho_idx = np.argmax(np.cumsum(rho, axis=-1), axis=-1)
    if v.ndim == 1:
        theta = cssv[rho_idx] / (rho_idx + 1)
        return np.maximum(v - theta, 0.0)
    rows = np.arange(v.shape[0])
    theta = cssv[rows, rho_idx] / (rho_idx + 1)
    return np.maximum(v - theta[:, None], 0.0)


def diging(
    targets: np.ndarray,
    adjacency: np.ndarray,
    step_size: float = 0.05,
    max_iters: int = 500,
    epsilon: float = 1e-3,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Run DIGing on the local quadratic objectives f_i(x) = ||x - p_i||^2.

    Parameters
    ----------
    targets : np.ndarray of shape (L, n_classes)
        Each row is agent i's target probability vector p_i.
    adjacency : np.ndarray of shape (L, L)
        0/1 with zero diagonal.  The mixing matrix is built via Metropolis-
        Hastings to be doubly stochastic.
    step_size : float
        Scalar step size, tuned in {0.01, 0.05, 0.1, 0.5} per the paper.
    max_iters : int
    epsilon : float
    weights : np.ndarray of shape (L,), optional
        Ground-truth reliability weights ("unfair advantage" variant).  If
        provided, gradients are scaled by these weights.

    Returns
    -------
    np.ndarray of shape (L, n_classes)
        Final estimates per agent (rows agree up to convergence tolerance).
    """
    L, n = targets.shape
    deg = adjacency.sum(axis=1).astype(np.float64)
    W = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        for j in range(L):
            if i == j:
                continue
            if adjacency[i, j]:
                W[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))
        W[i, i] = 1.0 - W[i, :].sum()

    if weights is None:
        weights = np.ones(L, dtype=np.float64)

    def grad(x: np.ndarray) -> np.ndarray:
        # f_i(x_i) = 0.5 * w_i * ||x_i - p_i||^2 -> grad = w_i * (x_i - p_i)
        return weights[:, None] * (x - targets)

    x = targets.copy()
    g_prev = grad(x)
    y = g_prev.copy()

    for _ in range(max_iters):
        x_new = W @ x - step_size * y
        x_new = _project_simplex(x_new)
        g_new = grad(x_new)
        y = W @ y + (g_new - g_prev)

        if np.abs(x_new - x).max() < epsilon:
            x = x_new
            break
        x = x_new
        g_prev = g_new

    return x
