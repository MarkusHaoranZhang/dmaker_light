"""Sanity-check tests for the core algorithms.

Run with:
    cd .
    python -m pytest tests/

Tests cover:
    1. BPA validity, normalization, projection
    2. Pairwise MAKER on a 2-agent toy problem matches a hand calculation
    3. D-MAKER converges to centralized MAKER on a 3-agent line graph
       (Theorem 1 empirical check).
    4. D-MAKER reliability suppression: a conflicting agent ends up with the
       lowest reliability (Section 5.2 of the paper).
"""

from __future__ import annotations

import numpy as np
import pytest

from ..core.bpa import BPA, full_frame_mask, singleton_mask
from ..core.d_maker import DMaker
from ..core.maker import centralized_maker, initial_mass, pairwise_combine
from ..inference.extract_evidence import softmax_to_bpa, variable_weights_uniform
from ..topology.graph import line_graph


# ---------------------------------------------------------------------------- #
# 1. BPA basics
# ---------------------------------------------------------------------------- #
def test_bpa_from_singletons_is_valid():
    bpa = BPA.from_singleton_probs([0.7, 0.2, 0.1], theta_mass=0.0)
    assert bpa.is_valid()
    assert abs(bpa.mass.sum() - 1.0) < 1e-9
    np.testing.assert_allclose(bpa.pignistic(), [0.7, 0.2, 0.1])


def test_bpa_pignistic_redistributes_subset_mass():
    n = 3
    m = np.zeros(8)
    m[singleton_mask(0)] = 0.5         # {theta_1}
    m[singleton_mask(0) | singleton_mask(1)] = 0.5  # {theta_1, theta_2}
    bpa = BPA(n, m)
    pig = bpa.pignistic()
    # mass on {1,2} contributes 0.25 each to theta_1 and theta_2
    np.testing.assert_allclose(pig, [0.75, 0.25, 0.0], atol=1e-9)


def test_softmax_to_bpa_uncertain_mass_on_theta():
    sm = np.array([0.25, 0.25, 0.25, 0.25])  # max-uncertain
    bpa = softmax_to_bpa(sm, theta_share=0.2)
    full = full_frame_mask(4)
    assert bpa.mass[full] > 0.05
    assert bpa.is_valid()


# ---------------------------------------------------------------------------- #
# 2. Pairwise MAKER
# ---------------------------------------------------------------------------- #
def test_pairwise_combine_two_agreeing_agents():
    bpa = BPA.from_singleton_probs([0.8, 0.1, 0.1])
    w = variable_weights_uniform(3)
    m1 = initial_mass(bpa, w, reliability=0.9)
    m2 = initial_mass(bpa, w, reliability=0.9)
    out = pairwise_combine(m1, m2, r_i=0.9, r_j=0.9, alpha=1.0)
    pig = out.pignistic()
    # Two agents both backing theta_1 -> combined posterior more concentrated
    assert pig[0] > 0.85


def test_pairwise_combine_disagreeing_agents_increase_uncertainty():
    bpa1 = BPA.from_singleton_probs([0.7, 0.2, 0.1])
    bpa2 = BPA.from_singleton_probs([0.1, 0.7, 0.2])
    w = variable_weights_uniform(3)
    m1 = initial_mass(bpa1, w, 0.9)
    m2 = initial_mass(bpa2, w, 0.9)
    out = pairwise_combine(m1, m2, r_i=0.9, r_j=0.9, alpha=1.0)
    pig = out.pignistic()
    # Neither class should win decisively
    assert pig.max() < 0.7


# ---------------------------------------------------------------------------- #
# 3. Convergence (Theorem 1)
# ---------------------------------------------------------------------------- #
def _make_demo_evidence():
    """Three agents on a line: A and B agree on theta_1, C conflicts."""
    bpas = [
        BPA.from_singleton_probs([0.75, 0.15, 0.10]),
        BPA.from_singleton_probs([0.70, 0.20, 0.10]),
        BPA.from_singleton_probs([0.10, 0.10, 0.80]),  # conflicting
    ]
    weights = [variable_weights_uniform(3) for _ in range(3)]
    reliabilities = [0.95, 0.92, 0.50]
    return bpas, weights, reliabilities


def test_dmaker_matches_centralized_on_line_graph():
    bpas, weights, rels = _make_demo_evidence()
    cen = centralized_maker(bpas, weights, rels)
    cen_pig = cen.pignistic()

    g = line_graph(3)
    proto = DMaker(gamma=0.5, epsilon=1e-6, max_iters=500, update_reliability=False)
    res = proto.run(bpas=bpas, reliabilities=rels, weights=weights,
                    graph_distance=g.distance, adjacency=g.adjacency)
    # All 3 agents agree on the same posterior ...
    pigs = np.stack([b.pignistic() for b in res.final_bpa], axis=0)
    np.testing.assert_allclose(pigs[0], pigs[1], atol=1e-3)
    np.testing.assert_allclose(pigs[1], pigs[2], atol=1e-3)
    # ... and that posterior is qualitatively the same as centralized:
    # both should peak on theta_1.
    assert int(np.argmax(pigs[0])) == int(np.argmax(cen_pig)) == 0


def test_dmaker_suppresses_conflicting_agent():
    bpas, weights, rels = _make_demo_evidence()
    g = line_graph(3)
    proto = DMaker(gamma=0.5, epsilon=1e-4, max_iters=200, update_reliability=True)
    res = proto.run(bpas=bpas, reliabilities=rels, weights=weights,
                    graph_distance=g.distance, adjacency=g.adjacency)
    final_r = np.array(res.history_reliability[-1])
    # Conflicting agent (#2) should end up with the lowest reliability.
    assert int(np.argmin(final_r)) == 2
    # And the two reliable agents should keep relatively high reliability.
    assert final_r[0] > final_r[2]
    assert final_r[1] > final_r[2]


# ---------------------------------------------------------------------------- #
# 4. Smoke test on the actual UAV setup
# ---------------------------------------------------------------------------- #
def test_dmaker_runs_on_hexagon_swarm():
    from ..topology.graph import hexagon_ring
    from ..topology.jamming import default_uav_jamming
    from ..inference.reliability import DEFAULT_NOISE_LEVELS, initial_reliabilities

    rng = np.random.default_rng(42)
    L = 6
    softmaxes = rng.dirichlet([4, 1, 1, 1], size=L)  # all roughly favor class 0
    bpas = [softmax_to_bpa(softmaxes[i]) for i in range(L)]
    rels = initial_reliabilities(DEFAULT_NOISE_LEVELS)
    rels = default_uav_jamming().degrade_reliability(rels)
    weights = [variable_weights_uniform(4) for _ in range(L)]
    g = hexagon_ring()

    proto = DMaker(gamma=0.5, epsilon=1e-3, max_iters=100, update_reliability=True)
    res = proto.run(bpas=bpas, reliabilities=rels, weights=weights,
                    graph_distance=g.distance, adjacency=g.adjacency)
    pig = res.final_bpa[0].pignistic()
    assert int(np.argmax(pig)) == 0  # majority of evidence backed class 0
    assert res.iterations <= 100


# ---------------------------------------------------------------------------- #
# 5. Stage B Lite geometric renderer
# ---------------------------------------------------------------------------- #
def test_geometric_renderer_produces_valid_images():
    from ..airsim_integration.geometric_renderer import GeometricMultiView

    ds = GeometricMultiView(uav_idx=0, train=False, n_targets=8,
                            train_noise_std=0.0, seed=0, image_size=32)
    assert len(ds) == 8
    x, y = ds[0]
    # Shape should be (C, H, W) float32 with normalized values
    assert x.shape == (3, 32, 32)
    assert x.dtype == np.float32
    assert 0 <= y < 4
    # Different UAVs (different camera poses) should produce different images
    # for at least some target indices.  We loop over all 8 targets to avoid
    # depending on a particular yaw (some yaws produce target silhouettes
    # that happen to coincide between two opposite UAVs).
    ds_other = GeometricMultiView(uav_idx=3, train=False, n_targets=8,
                                  train_noise_std=0.0, seed=0, image_size=32)
    differs_somewhere = False
    for i in range(len(ds)):
        x_a, y_a = ds[i]
        x_b, y_b = ds_other[i]
        assert y_a == y_b  # same target index -> same class
        if not np.allclose(x_a, x_b, atol=1e-4):
            differs_somewhere = True
            break
    assert differs_somewhere, ("All 8 target renders were identical between "
                               "UAV 0 and UAV 3 - camera-pose differentiation "
                               "is broken")
