"""Communication topologies for the UAV swarm.

The paper uses a 6-UAV scenario where the topology follows physical proximity.
We default to a hexagon ring (each UAV is connected to its 2 nearest spatial
neighbors), which matches the 6-vertex regular cycle and produces a graph
diameter of 3.

We also expose helpers for line, ring, complete, and random graphs used in
the extended studies (Section 5.5 of the paper).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CommGraph:
    """Communication graph metadata required by D-MAKER and baselines."""

    L: int
    adjacency: np.ndarray         # (L, L) bool / 0-1 with zero diagonal
    distance: np.ndarray          # (L, L) shortest-path hop counts
    positions: np.ndarray         # (L, 3) NED positions of UAVs (m)

    @property
    def diameter(self) -> int:
        return int(self.distance[self.distance < np.inf].max())

    @property
    def degrees(self) -> np.ndarray:
        return self.adjacency.sum(axis=1).astype(np.int32)


# ---------------------------------------------------------------------------- #
# Builders
# ---------------------------------------------------------------------------- #
def hexagon_ring(radius: float = 30.0, altitude: float = 25.0) -> CommGraph:
    """6-UAV hexagonal observation ring around the origin.

    UAVs are placed at the vertices of a regular hexagon at constant altitude.
    The communication graph is the natural 6-cycle: each UAV talks to its two
    spatial neighbors.

    NED convention: x = north, y = east, z = down.  Altitude here is the
    height above ground, so the NED z-coordinate is -altitude.
    """
    L = 6
    angles = np.linspace(0.0, 2.0 * np.pi, L, endpoint=False)
    positions = np.stack(
        [
            radius * np.cos(angles),       # north (x)
            radius * np.sin(angles),       # east  (y)
            -altitude * np.ones(L),        # down  (z)
        ],
        axis=1,
    )
    adjacency = np.zeros((L, L), dtype=np.int32)
    for i in range(L):
        adjacency[i, (i + 1) % L] = 1
        adjacency[i, (i - 1) % L] = 1
    distance = floyd_warshall(adjacency)
    return CommGraph(L=L, adjacency=adjacency, distance=distance, positions=positions)


def proximity_graph(positions: np.ndarray, comm_range: float) -> CommGraph:
    """Range-based proximity graph from arbitrary UAV positions."""
    L = positions.shape[0]
    diff = positions[:, None, :] - positions[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    adjacency = ((dist > 0) & (dist <= comm_range)).astype(np.int32)
    return CommGraph(L=L, adjacency=adjacency, distance=floyd_warshall(adjacency), positions=positions)


def line_graph(L: int, spacing: float = 10.0, altitude: float = 25.0) -> CommGraph:
    positions = np.stack(
        [
            spacing * np.arange(L, dtype=np.float64),
            np.zeros(L),
            -altitude * np.ones(L),
        ],
        axis=1,
    )
    adjacency = np.zeros((L, L), dtype=np.int32)
    for i in range(L - 1):
        adjacency[i, i + 1] = 1
        adjacency[i + 1, i] = 1
    return CommGraph(L=L, adjacency=adjacency, distance=floyd_warshall(adjacency), positions=positions)


def ring_graph(L: int, radius: float = 30.0, altitude: float = 25.0) -> CommGraph:
    angles = np.linspace(0.0, 2.0 * np.pi, L, endpoint=False)
    positions = np.stack(
        [
            radius * np.cos(angles),
            radius * np.sin(angles),
            -altitude * np.ones(L),
        ],
        axis=1,
    )
    adjacency = np.zeros((L, L), dtype=np.int32)
    for i in range(L):
        adjacency[i, (i + 1) % L] = 1
        adjacency[i, (i - 1) % L] = 1
    return CommGraph(L=L, adjacency=adjacency, distance=floyd_warshall(adjacency), positions=positions)


def random_graph(L: int, p_edge: float = 0.3, seed: int = 0,
                 altitude: float = 25.0, scale: float = 30.0) -> CommGraph:
    """Erdos-Renyi style random graph (forced connected via spanning tree)."""
    rng = np.random.default_rng(seed)
    positions = scale * rng.standard_normal((L, 2))
    positions = np.concatenate([positions, -altitude * np.ones((L, 1))], axis=1)

    adjacency = np.zeros((L, L), dtype=np.int32)
    # Random spanning tree to guarantee connectedness
    perm = rng.permutation(L)
    for k in range(1, L):
        a, b = perm[k], perm[rng.integers(0, k)]
        adjacency[a, b] = adjacency[b, a] = 1
    # Add extra edges with probability p_edge
    for i in range(L):
        for j in range(i + 1, L):
            if adjacency[i, j] == 0 and rng.random() < p_edge:
                adjacency[i, j] = adjacency[j, i] = 1
    return CommGraph(L=L, adjacency=adjacency, distance=floyd_warshall(adjacency), positions=positions)


# ---------------------------------------------------------------------------- #
# Floyd-Warshall on a 0/1 adjacency
# ---------------------------------------------------------------------------- #
def floyd_warshall(adj: np.ndarray) -> np.ndarray:
    L = adj.shape[0]
    INF = np.iinfo(np.int32).max // 4
    d = np.where(adj > 0, 1, INF).astype(np.int32)
    np.fill_diagonal(d, 0)
    for k in range(L):
        d = np.minimum(d, d[:, k, None] + d[None, k, :])
    return d
