"""Reproduce Figure 4 of the paper (effect of mis-specified dependence).

Section 5.5 of the paper:
    "We simulate a scenario where two reliable agents share the same sensor
     batch, meaning their true dependence is significantly stronger than
     predicted by the local Markov assumption. ... D-MAKER's calibration
     error tracks the centralized benchmark almost exactly during the first
     five iterations and then drifts upward, eventually exceeding it by
     approximately 20% at convergence."
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..config import N_CLASSES
from ..core.bpa import BPA
from ..core.d_maker import DMaker
from ..core.maker import centralized_maker
from ..eval.metrics import brier_score
from ..inference.extract_evidence import softmax_to_bpa, variable_weights_uniform
from ..inference.reliability import DEFAULT_NOISE_LEVELS, initial_reliabilities
from ..topology.graph import hexagon_ring


def shannon_entropy(p: np.ndarray) -> float:
    p = np.maximum(p, 1e-12)
    return float(-(p * np.log(p)).sum())


def make_correlated_evidence(rng: np.random.Generator, L: int = 6,
                             n_classes: int = N_CLASSES, n_targets: int = 100):
    """Generate evidence where UAVs 0 and 1 share a 'sensor batch'.

    Concretely, we sample a *shared latent observation* for UAVs 0 and 1 and
    add a small per-UAV perturbation, while UAVs 2..5 are conditionally
    independent.  The graph distance places UAVs 0 and 1 close (adjacent on
    the hexagon ring), so the local-Markov dependence model
    bar_alpha = exp(-gamma * 1) ~= 0.6 *underestimates* the true dependence.
    """
    softmaxes = np.zeros((n_targets, L, n_classes), dtype=np.float64)
    labels = rng.integers(0, n_classes, size=n_targets)
    for t in range(n_targets):
        true = int(labels[t])
        # Shared latent for UAVs 0 and 1
        alpha_shared = np.array([10.0] * n_classes)
        alpha_shared[true] = 50.0
        latent = rng.dirichlet(alpha_shared)
        eps0 = rng.dirichlet(np.array([1.0] * n_classes))
        eps1 = rng.dirichlet(np.array([1.0] * n_classes))
        sm0 = 0.85 * latent + 0.15 * eps0
        sm1 = 0.85 * latent + 0.15 * eps1
        softmaxes[t, 0] = sm0 / sm0.sum()
        softmaxes[t, 1] = sm1 / sm1.sum()
        # Independent UAVs 2..5
        for i in range(2, L):
            alpha_i = np.array([1.0] * n_classes)
            alpha_i[true] = max(8.0 - 16.0 * DEFAULT_NOISE_LEVELS[i], 2.0)
            softmaxes[t, i] = rng.dirichlet(alpha_i)
    return softmaxes, labels


def trajectory_for_target(bpas, rels, weights, graph, max_iters: int = 30):
    """Run D-MAKER while logging entropy & Brier per iteration vs centralized."""
    proto = DMaker(gamma=0.5, epsilon=1e-9, max_iters=max_iters,
                   update_reliability=True)
    res = proto.run(bpas, rels, weights, graph.distance, graph.adjacency)
    return res.history_mass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results")
    p.add_argument("--n-targets", type=int, default=80)
    p.add_argument("--max-iters", type=int, default=20)
    args = p.parse_args()

    rng = np.random.default_rng(0)
    sm, lb = make_correlated_evidence(rng, n_targets=args.n_targets)
    L = sm.shape[1]
    graph = hexagon_ring()
    rels0 = initial_reliabilities(DEFAULT_NOISE_LEVELS)
    weights = [variable_weights_uniform(N_CLASSES) for _ in range(L)]

    # Per-iteration aggregated entropy and Brier across targets
    K = args.max_iters + 1
    ent_dmaker = np.zeros(K)
    brier_dmaker = np.zeros(K)
    cnt = np.zeros(K)

    cen_pigs = []
    cen_briers = []
    for t in range(args.n_targets):
        bpas = [softmax_to_bpa(sm[t, i]) for i in range(L)]
        # Centralized reference (one-shot)
        cen = centralized_maker(bpas, weights, rels0)
        cen_pig = cen.pignistic()
        cen_pigs.append(cen_pig)
        # one-hot label
        oh = np.eye(N_CLASSES)[lb[t]]
        cen_briers.append(float(((cen_pig - oh) ** 2).sum()))

        # D-MAKER trajectory
        hist_m = trajectory_for_target(bpas, rels0, weights, graph,
                                        max_iters=args.max_iters)
        for k, snap in enumerate(hist_m):
            pig0 = snap[0].pignistic()
            ent_dmaker[k] += shannon_entropy(pig0)
            brier_dmaker[k] += float(((pig0 - oh) ** 2).sum())
            cnt[k] += 1
    ent_dmaker /= np.maximum(cnt, 1)
    brier_dmaker /= np.maximum(cnt, 1)
    ent_cen = float(np.mean([shannon_entropy(p) for p in cen_pigs]))
    brier_cen = float(np.mean(cen_briers))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    iters = np.arange(K)

    axes[0].plot(iters, ent_dmaker, "o-", color="tab:blue", label="D-MAKER")
    axes[0].axhline(ent_cen, linestyle="--", color="k", label="Centralized MAKER")
    axes[0].set_title("(a) Posterior entropy under mis-specified dependence")
    axes[0].set_xlabel("Iteration $k$")
    axes[0].set_ylabel("Shannon entropy")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(iters, brier_dmaker, "o-", color="tab:blue", label="D-MAKER")
    axes[1].axhline(brier_cen, linestyle="--", color="k", label="Centralized MAKER")
    axes[1].set_title("(b) Brier score under mis-specified dependence")
    axes[1].set_xlabel("Iteration $k$")
    axes[1].set_ylabel("Brier score")
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.5)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "fig_misspec.pdf")
    print(f"Wrote {out / 'fig_misspec.pdf'}")


if __name__ == "__main__":
    main()
