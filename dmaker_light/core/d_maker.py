"""D-MAKER: Distributed Maximum Likelihood Evidential Reasoning.

Implements Section 4 of the paper.  Each agent maintains an ERPS distribution,
exchanges it with its graph neighbors, and performs neighbor-wise conjunctive
combination using a topology-driven dependence index (Assumption 1, Eq. (12)).

The protocol provably converges to the centralized MAKER result on a connected
graph after at most ``D`` iterations, where ``D`` is the graph diameter
(Theorem 1).

Public entry point:
    DMaker.run(bpas, reliabilities, weights, graph) -> dict
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .bpa import BPA, EPS, intersection_table
from .maker import initial_mass, pairwise_combine


def exp_decay(gamma: float = 0.5) -> Callable[[int], float]:
    """phi(d) = exp(-gamma * d).  Default decay used throughout the paper."""
    return lambda d: float(np.exp(-gamma * d))


@dataclass
class DMakerResult:
    """Container for D-MAKER's outputs at a single time step."""

    final_bpa: List[BPA]                       # length L: per-agent final ERPS
    iterations: int                            # number of iterations executed
    history_mass: List[List[BPA]]              # [k][i] -> BPA at iter k for agent i
    history_reliability: List[List[float]]     # [k][i] -> reliability estimate
    converged: bool                            # whether stopping criterion was met


@dataclass
class DMaker:
    """D-MAKER iterative protocol.

    Parameters
    ----------
    gamma : float
        Decay parameter of the dependence function phi(d) = exp(-gamma * d).
        Paper default: 0.5.
    epsilon : float
        Convergence threshold on the max-element change in the mass vector.
        Paper default: 1e-3.
    max_iters : int
        Maximum iterations per time step.  Paper default: 200.
    update_reliability : bool
        If True, re-estimate r_i^{(t,k)} at every iteration from the current
        belief consistency.  This is what produces the "audit trace" reported
        in Section 5 (W-R Separation, Conflict Traceability).  Convergence
        properties of Theorem 1 hold under fixed reliabilities; with
        re-estimation, the recursion becomes a contraction in practice and
        converges within max_iters in all our experiments.
    aggressive_suppression : bool
        If True, use a quadratic conflict penalty AND compare the agent's
        original observation to the consensus (instead of its current
        D-MAKER state).  This drives systematically conflicting agents below
        0.2 within a few iterations, matching the demo in Section 5.2.
        If False (default), use a linear penalty applied to the current
        D-MAKER state, which produces stable W-R Separation and Conflict
        Traceability in continuous-quality settings (Section 5.4).
    """

    gamma: float = 0.5
    epsilon: float = 1e-3
    max_iters: int = 200
    update_reliability: bool = True
    aggressive_suppression: bool = False

    # ------------------------------------------------------------------ #
    # Reliability re-estimation
    # ------------------------------------------------------------------ #
    @staticmethod
    def _reliability_from_consistency(
        own: BPA, neighbor_msgs: Sequence[BPA], prior_r: float,
        aggressive: bool = False,
    ) -> float:
        """Update r_i based on agreement between own pignistic and neighbors'.

        Following the MAKER reliability semantics: when an agent's report
        consistently disagrees with the *aggregated* belief of its neighbors,
        its reliability is discounted; when it agrees, reliability is largely
        preserved.

        Two penalty schedules are supported:

        - Linear (default, ``aggressive=False``): penalty = max(0, conflict - tau).
          Produces gradual reliability separation suitable for ranked W-R
          correlation in continuous-quality settings (Section 5.4).
        - Quadratic (``aggressive=True``): penalty = excess + 0.5 * excess^2
          where excess = (conflict - tau) / (1 - tau).  Drives systematically
          conflicting agents below 0.2 within a few iterations, matching the
          Section 5.2 reliability-trajectory demo.
        """
        if not neighbor_msgs:
            return prior_r
        own_pig = own.pignistic()
        nb_pigs = np.stack([nb.pignistic() for nb in neighbor_msgs], axis=0)
        consensus = nb_pigs.mean(0)
        conflict_to_consensus = 0.5 * float(np.abs(own_pig - consensus).sum())
        tau = 0.20
        if conflict_to_consensus <= tau:
            penalty = 0.0
        elif aggressive:
            excess = (conflict_to_consensus - tau) / max(1.0 - tau, 1e-9)
            penalty = min(1.0, excess ** 2 + 0.5 * excess)
        else:
            penalty = conflict_to_consensus - tau
        smoothing = 0.5
        new_r = (1 - smoothing) * prior_r + smoothing * prior_r * (1.0 - penalty)
        return float(np.clip(new_r, 0.01, 0.99))

    # ------------------------------------------------------------------ #
    # Main protocol (single time step)
    # ------------------------------------------------------------------ #
    def run(
        self,
        bpas: Sequence[BPA],
        reliabilities: Sequence[float],
        weights: Sequence[np.ndarray],
        graph_distance: np.ndarray,
        adjacency: np.ndarray,
    ) -> DMakerResult:
        """Run the D-MAKER protocol for one evidence snapshot.

        Parameters
        ----------
        bpas : sequence of BPA, length L
            Raw per-agent BPAs p_{theta,i}^{(t)}.
        reliabilities : sequence of float, length L
            Initial reliabilities r_i^{(t)} (intrinsic + jamming combined).
        weights : sequence of np.ndarray, length L
            Variable weights w_{theta,i}.
        graph_distance : np.ndarray of shape (L, L)
            Shortest-path distances in the communication graph.  Diagonal is 0.
        adjacency : np.ndarray of shape (L, L), boolean or 0/1
            Direct neighbor matrix.  Diagonal is False.

        Returns
        -------
        DMakerResult
        """
        L = len(bpas)
        if not (len(reliabilities) == len(weights) == L):
            raise ValueError("Per-agent inputs must have matching length L")
        if graph_distance.shape != (L, L) or adjacency.shape != (L, L):
            raise ValueError("graph_distance / adjacency must be (L, L)")

        n_classes = bpas[0].n_classes
        inter = intersection_table(n_classes)
        phi = exp_decay(self.gamma)

        # Iteration k = 0 : initialize ERPS distributions (Eq. (3))
        current_m: List[BPA] = [
            initial_mass(bpas[i], weights[i], reliabilities[i]) for i in range(L)
        ]
        current_r: List[float] = list(map(float, reliabilities))

        history_mass: List[List[BPA]] = [list(b.copy() for b in current_m)]
        history_r: List[List[float]] = [list(current_r)]

        converged = False
        iter_count = 0
        for k in range(1, self.max_iters + 1):
            # Step 1: Communication (snapshot previous iteration's state)
            prev_m = current_m
            prev_r = list(current_r)

            new_m: List[BPA] = []
            new_r: List[float] = []
            max_delta = 0.0

            for i in range(L):
                # Collect neighbor messages
                neighbors = [j for j in range(L) if adjacency[i, j]]

                # Step 2: Pairwise combination of own state with each neighbor.
                # By associativity (Eq. (16)), order is irrelevant.
                acc = prev_m[i].copy()
                r_acc = prev_r[i]
                for j in neighbors:
                    alpha = phi(int(graph_distance[i, j]))
                    acc = pairwise_combine(
                        acc,
                        prev_m[j],
                        r_i=r_acc,
                        r_j=prev_r[j],
                        weight_index=1.0,
                        alpha=alpha,
                        inter_table=inter,
                    )
                    # de Morgan-like reliability update for the running aggregate
                    r_acc = 1.0 - (1.0 - r_acc) * (1.0 - prev_r[j])

                # Step 3: Update local estimate (already normalized inside
                # pairwise_combine)
                new_m.append(acc)

                # Optional reliability re-estimation from neighbor consistency.
                # In aggressive mode (Section 5.2 demo) we compare the
                # agent's *original* observation against the consensus,
                # which keeps a systematically conflicting agent under
                # discount even after its evidence has propagated.
                # In default mode we compare the current D-MAKER state,
                # which produces stable W-R Separation in continuous-
                # quality settings (Section 5.4).
                if self.update_reliability and neighbors:
                    if self.aggressive_suppression and hasattr(bpas[i], "pignistic"):
                        own_bpa = bpas[i]
                    else:
                        own_bpa = prev_m[i]
                    new_r.append(
                        self._reliability_from_consistency(
                            own=own_bpa,
                            neighbor_msgs=[prev_m[j] for j in neighbors],
                            prior_r=prev_r[i],
                            aggressive=self.aggressive_suppression,
                        )
                    )
                else:
                    new_r.append(prev_r[i])

                # Track max change for stopping criterion (Eq. (14))
                delta = float(np.abs(new_m[i].mass - prev_m[i].mass).max())
                if delta > max_delta:
                    max_delta = delta

            current_m = new_m
            current_r = new_r
            history_mass.append([b.copy() for b in current_m])
            history_r.append(list(current_r))
            iter_count = k

            if max_delta < self.epsilon:
                converged = True
                break

        return DMakerResult(
            final_bpa=current_m,
            iterations=iter_count,
            history_mass=history_mass,
            history_reliability=history_r,
            converged=converged,
        )
