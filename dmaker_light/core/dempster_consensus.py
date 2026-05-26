"""Dempster's rule with iterative neighbor combination (Denoeux 2020 baseline).

Reference:
    Denoeux, "Distributed combination of belief functions",
    Information Fusion, 2020.

Implementation:
    The "Dempster + Consensus" baseline is the *distributed* implementation of
    Dempster's rule.  At every iteration, each agent combines its current BPA
    with each of its neighbors' BPAs via Dempster's conjunctive rule, then
    normalizes (which removes any conflict mass).  Because Dempster's rule is
    associative and commutative, after enough iterations on a connected graph,
    every agent's BPA converges to the global Dempster combination of all
    initial BPAs (Denoeux 2020, Theorem 1).

This is the *distributed evidence reasoning* baseline.  It distributes the
*computation* of Dempster's rule but, unlike D-MAKER:

    * It does not distinguish between agent weight and evidence reliability:
      Dempster's rule treats all sources symmetrically.
    * It does not model inter-agent dependence beyond the implicit
      independence assumption of Dempster's rule.
    * It cannot produce per-agent reliability traces (hence N/A in Table 4
      for W-R Separation and Conflict Traceability).
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .bpa import BPA, EPS, intersection_table, num_subsets


def dempster_pairwise(m_i: BPA, m_j: BPA,
                      inter_table: np.ndarray | None = None) -> BPA:
    """Dempster's rule of combination for two BPAs.

    m(theta) = (1 / (1 - K)) * sum_{A cap B = theta != empty} m_i(A) * m_j(B)
    K       =                   sum_{A cap B = empty}        m_i(A) * m_j(B)
    """
    if m_i.n_classes != m_j.n_classes:
        raise ValueError("BPAs must share the frame")
    n = m_i.n_classes
    s = num_subsets(n)
    if inter_table is None:
        inter_table = intersection_table(n)

    out = np.zeros(s, dtype=np.float64)
    outer = np.outer(m_i.mass, m_j.mass)
    np.add.at(out, inter_table.ravel(), outer.ravel())

    # Conflict (mass on empty set) -> normalize away
    conflict = out[0]
    out[0] = 0.0
    s_remain = out.sum()
    if s_remain <= EPS:
        # Total conflict: fall back to vacuous BPA
        return BPA.vacuous(n)
    out /= s_remain
    return BPA(n, out)


def dempster_consensus(
    bpas: Sequence[BPA],
    adjacency: np.ndarray,
    max_iters: int = 50,
    epsilon: float = 1e-3,
) -> List[BPA]:
    """Iterative pairwise-Dempster protocol over the communication graph.

    At each iteration, every agent updates its local BPA by Dempster-combining
    it with each neighbor's BPA from the previous iteration.  This is the
    "Dempster + Consensus" scheme of Denoeux (2020): the consensus is reached
    in the space of belief functions rather than in the algebraic space of
    weights, but the aggregation operator is Dempster's rule.

    On a connected graph, every agent's BPA converges to the global Dempster
    combination of all initial BPAs in at most ``D`` iterations, where ``D``
    is the graph diameter (analogous to Theorem 1 of the D-MAKER paper).
    """
    L = len(bpas)
    n_classes = bpas[0].n_classes
    inter = intersection_table(n_classes)

    current = [b.copy() for b in bpas]

    for _ in range(max_iters):
        prev = current
        new_state: List[BPA] = []
        max_delta = 0.0
        for i in range(L):
            acc = prev[i]
            for j in range(L):
                if adjacency[i, j]:
                    acc = dempster_pairwise(acc, prev[j], inter_table=inter)
            new_state.append(acc)
            delta = float(np.abs(new_state[i].mass - prev[i].mass).max())
            if delta > max_delta:
                max_delta = delta
        current = new_state
        if max_delta < epsilon:
            break
    return current
