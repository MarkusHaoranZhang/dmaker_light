"""Centralized MAKER conjunctive combination rule.

This is the theoretical upper bound for any distributed protocol in the paper.
It assumes simultaneous access to all agents' evidence in a global joint
probability space.

Implements the conjunctive rule used in Eqs. (8)-(10) of the paper, applied to
all L agents at once.  D-MAKER is required to converge to this output.

Notation (matches the paper):
    p_{theta,i}   : agent i's basic probability on subset theta
    w_{theta,i}   : variable weight (intrinsic sensor quality, in [0, 1])
    r_i           : evidence reliability (current observation quality, in [0, 1))
    alpha_{A,i,B,j}: interdependence index between agents i and j on (A, B)
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .bpa import (
    BPA,
    EPS,
    full_frame_mask,
    intersection_table,
    num_subsets,
    singleton_mask,
)


# ---------------------------------------------------------------------------- #
# Initial mass construction (Eq. (3) of the paper)
# ---------------------------------------------------------------------------- #
def initial_mass(
    bpa: BPA,
    weights: np.ndarray,
    reliability: float,
) -> BPA:
    """Construct the per-agent ERPS distribution m_i^{(t,0)}.

    Eq. (3) of the paper:

        m_{theta,i}^{(t,0)}      = omega_i * w_{theta,i} * p_{theta,i}^{(t)}
        m_{2^Theta,i}^{(t,0)}    = omega_i * (1 - r_i^{(t)})
        omega_i = 1 / (sum_theta w_{theta,i} * p_{theta,i}^{(t)} + (1 - r_i^{(t)}))

    Parameters
    ----------
    bpa : BPA
        The agent's raw basic probability distribution p_{theta,i}.
    weights : np.ndarray
        Variable weights w_{theta,i} for every subset, shape (2**n_classes,).
        Use ``np.ones`` for the state-independent case.
    reliability : float
        Current evidence reliability r_i^{(t)} in [0, 1).
    """
    if not (0.0 <= reliability < 1.0):
        raise ValueError(f"reliability must be in [0, 1), got {reliability}")
    n = bpa.n_classes
    full = full_frame_mask(n)

    weighted = weights * bpa.mass  # element-wise
    s = float(weighted.sum())
    omega = 1.0 / (s + (1.0 - reliability) + EPS)

    m = np.zeros(num_subsets(n), dtype=np.float64)
    m[:] = omega * weighted
    # The (1 - r_i) term goes onto the residual 2^Theta slot (the full frame).
    # This *adds* to whatever weight*p mass landed on Theta itself.
    m[full] += omega * (1.0 - reliability)
    return BPA(n, m).normalized()


# ---------------------------------------------------------------------------- #
# Pairwise MAKER conjunctive combination (Eq. (8) of the paper)
# ---------------------------------------------------------------------------- #
def pairwise_combine(
    m_i: BPA,
    m_j: BPA,
    r_i: float,
    r_j: float,
    weight_index: float = 1.0,
    alpha: float = 1.0,
    inter_table: np.ndarray | None = None,
) -> BPA:
    """Conjunctive combination of two ERPS distributions.

    Implements Eq. (8) of the paper:

        m_hat_{theta,(i,j)} = (1 - r_j) * m_{theta,i}
                            + (1 - r_i) * m_{theta,j}
                            + bar_omega_{i,j} * sum_{A,B: A cap B = theta}
                                  bar_w * bar_alpha * m_{A,i} * m_{B,j}

    with ``bar_omega_{i,j} = 1 / (1 - r_i * r_j)`` (Eq. (9)).

    For the symmetric, state-independent case used throughout this paper,
    ``weight_index = 1`` and a single scalar ``alpha`` is shared across all
    (A, B) pairs.

    Parameters
    ----------
    m_i, m_j : BPA
        ERPS distributions for agents i and j (must share n_classes).
    r_i, r_j : float
        Evidence reliabilities, both in [0, 1).
    weight_index : float
        bar_w_{A,i,B,j} from Eq. (10).  Default 1 (state-independent weights).
    alpha : float
        bar_alpha_{A,i,B,j} from Eq. (12).  Default 1 (independent evidence).
    inter_table : np.ndarray, optional
        Precomputed intersection bitmask table (see ``intersection_table``).
        If None, computed on the fly.

    Returns
    -------
    BPA
        Combined and renormalized BPA.
    """
    if m_i.n_classes != m_j.n_classes:
        raise ValueError("BPAs must share the frame of discernment")
    n = m_i.n_classes
    s = num_subsets(n)

    if inter_table is None:
        inter_table = intersection_table(n)

    bar_omega = 1.0 / (1.0 - r_i * r_j + EPS)

    # Discounted self-evidence terms
    out = np.zeros(s, dtype=np.float64)
    out += (1.0 - r_j) * m_i.mass
    out += (1.0 - r_i) * m_j.mass

    # Orthogonal collective support: scatter-add over A x B intersections.
    # Vectorized version: outer product, then bincount-style accumulate.
    outer = np.outer(m_i.mass, m_j.mass) * (weight_index * alpha) * bar_omega
    # inter_table.ravel() gives the destination index for each (A, B) cell.
    np.add.at(out, inter_table.ravel(), outer.ravel())

    return BPA(n, out).normalized()


# ---------------------------------------------------------------------------- #
# Centralized MAKER over L agents (used as the upper bound)
# ---------------------------------------------------------------------------- #
def centralized_maker(
    bpas: Sequence[BPA],
    weights: Sequence[np.ndarray],
    reliabilities: Sequence[float],
    pairwise_alpha: np.ndarray | None = None,
) -> BPA:
    """Apply the conjunctive MAKER rule to all agents simultaneously.

    Because the conjunctive rule is associative (Eq. (16) of the paper), the
    'simultaneous' combination of L agents can be computed by sequential
    pairwise reductions, regardless of ordering.

    Parameters
    ----------
    bpas : sequence of BPA, length L
        Raw basic probability distributions p_{theta,i}.
    weights : sequence of np.ndarray, length L
        Variable weights for each agent.
    reliabilities : sequence of float, length L
        Per-agent reliabilities r_i.
    pairwise_alpha : np.ndarray of shape (L, L), optional
        Symmetric matrix of interdependence indices.  When None, all evidence
        is treated as independent (alpha = 1 for all i != j; alpha = 1 on the
        diagonal is unused).

    Returns
    -------
    BPA
        The centralized MAKER result over all L agents.
    """
    L = len(bpas)
    if not (len(weights) == len(reliabilities) == L):
        raise ValueError("Inputs must have matching length L")

    n = bpas[0].n_classes
    inter = intersection_table(n)

    # Initialize each agent's ERPS distribution
    m = [initial_mass(bpas[i], weights[i], reliabilities[i]) for i in range(L)]

    # Sequential pairwise reduction.
    # alpha_{0, k} is used when folding agent k into the running aggregate.
    # For the centralized result we use the prescribed pairwise_alpha matrix
    # if given; otherwise alpha = 1 (independent).
    acc = m[0]
    r_acc = reliabilities[0]
    for k in range(1, L):
        if pairwise_alpha is None:
            alpha = 1.0
        else:
            # When folding agent k into an aggregate that already contains
            # agents 0..k-1, we approximate the dependence by the *minimum*
            # of pairwise alphas (most conservative independence assumption
            # consistent with the paper's local Markov structure).
            alpha = float(min(pairwise_alpha[j, k] for j in range(k)))
        acc = pairwise_combine(
            acc,
            m[k],
            r_i=r_acc,
            r_j=reliabilities[k],
            weight_index=1.0,
            alpha=alpha,
            inter_table=inter,
        )
        # Update the effective reliability of the running aggregate.
        # Using the de Morgan-like update consistent with Eq. (9):
        #   1 - r_acc' = (1 - r_acc) * (1 - r_k)
        r_acc = 1.0 - (1.0 - r_acc) * (1.0 - reliabilities[k])

    return acc
