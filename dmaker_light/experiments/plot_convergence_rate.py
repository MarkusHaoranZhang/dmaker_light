"""Reproduce Figure 6 of the paper (convergence rate by topology).

Section 5.5 of the paper:
    "Figure 6 compares the convergence trajectories of D-MAKER on line, ring,
     and random graphs with L=20 agents."

We measure the per-iteration max-element change in the mass vector and plot
its decay across iteration count.  All topologies converge to the centralized
MAKER result; the random graph converges fastest and the line graph slowest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..core.bpa import BPA
from ..core.d_maker import DMaker
from ..core.maker import centralized_maker
from ..inference.extract_evidence import variable_weights_uniform
from ..topology.graph import line_graph, random_graph, ring_graph


def make_random_evidence(L: int, n_classes: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    bpas = []
    for _ in range(L):
        # Slight per-agent perturbation around a common centroid
        alpha = np.array([8.0] + [1.5] * (n_classes - 1))
        rng.shuffle(alpha)
        # Bring a global "favored" class
        alpha[0] = 8.0
        bpas.append(BPA.from_singleton_probs(rng.dirichlet(alpha)))
    weights = [variable_weights_uniform(n_classes) for _ in range(L)]
    rels = list(rng.uniform(0.6, 0.95, L))
    return bpas, weights, rels


def trajectory(graph, n_classes: int = 4, seed: int = 0):
    L = graph.L
    bpas, weights, rels = make_random_evidence(L, n_classes, seed=seed)
    proto = DMaker(gamma=0.5, epsilon=1e-7, max_iters=80, update_reliability=False)
    res = proto.run(bpas, rels, weights, graph.distance, graph.adjacency)
    cen = centralized_maker(bpas, weights, rels)
    cen_pig = cen.pignistic()
    distances = []
    for k in range(len(res.history_mass)):
        per_agent_pig = np.stack([b.pignistic() for b in res.history_mass[k]], axis=0)
        d = float(np.abs(per_agent_pig - cen_pig).max())
        distances.append(d)
    return distances


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results")
    p.add_argument("--L", type=int, default=20)
    args = p.parse_args()

    L = args.L
    line = line_graph(L)
    ring = ring_graph(L)
    rg = random_graph(L, p_edge=0.25, seed=0)

    print(f"Diameters: line={line.diameter}, ring={ring.diameter}, random={rg.diameter}")

    d_line = trajectory(line, seed=1)
    d_ring = trajectory(ring, seed=1)
    d_rand = trajectory(rg, seed=1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(d_line, "o-", label=f"Line graph (D={line.diameter})", color="tab:red")
    ax.semilogy(d_ring, "s-", label=f"Ring graph (D={ring.diameter})", color="tab:orange")
    ax.semilogy(d_rand, "^-", label=f"Random graph (D={rg.diameter})", color="tab:blue")
    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel(r"$\max_{i,\theta} |p_{\theta,i}^{(t,k)} - \hat{p}_{\theta,\mathrm{cen}}^{(t)}|$")
    ax.set_title(f"D-MAKER convergence on different topologies ($L={L}$)")
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.5)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "fig_convergence_rate.pdf")
    print(f"Wrote {out / 'fig_convergence_rate.pdf'}")


if __name__ == "__main__":
    main()
