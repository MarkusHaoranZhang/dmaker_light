"""Reproduce Figure 1 of the paper (probability mass + reliability trajectories).

Section 5.2 of the paper:
    "Figure 1 shows the probability mass trajectories on a 3-agent line graph
     where two agents are reliable and one is conflicting."

We extend this to also include the 6-UAV swarm scenario as Figure 1(c) in the
appendix-style supplementary material.

Output:
    results/fig_convergence.pdf  (3-panel: 3-agent / 6-UAV / reliability evol.)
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
from ..inference.reliability import DEFAULT_NOISE_LEVELS, initial_reliabilities
from ..topology.graph import hexagon_ring, line_graph


def trajectory_3agent_line() -> tuple[list[list[BPA]], list[list[float]],
                                      np.ndarray]:
    """Reproduce the demo from Section 5.2: two reliable + one conflicting.

    Per the paper:
        "the estimated reliability r_i of the conflicting agent drops from
         the initial 0.95 to below 0.2, while reliable agents' reliabilities
         remain above 0.8."
    """
    bpas = [
        BPA.from_singleton_probs([0.85, 0.10, 0.05]),
        BPA.from_singleton_probs([0.80, 0.15, 0.05]),
        BPA.from_singleton_probs([0.05, 0.05, 0.90]),  # systematically wrong
    ]
    weights = [variable_weights_uniform(3) for _ in range(3)]
    rels = [0.95, 0.95, 0.95]   # paper's "initial 0.95"
    g = line_graph(3)
    proto = DMaker(gamma=0.5, epsilon=1e-7, max_iters=40,
                   update_reliability=True, aggressive_suppression=True)
    res = proto.run(bpas, rels, weights, g.distance, g.adjacency)
    cen = centralized_maker(bpas, weights, rels)
    return res.history_mass, res.history_reliability, cen.pignistic()


def trajectory_6uav_hexagon() -> tuple[list[list[BPA]], list[list[float]], np.ndarray]:
    """Same trajectory analysis on the actual 6-UAV swarm scenario."""
    rng = np.random.default_rng(7)
    n_classes = 4
    L = 6
    # Most UAVs (0..3) favor class 0, UAVs 4-5 (jammed-equivalent) conflict.
    probs = []
    for i in range(L):
        if i < 4:
            v = rng.dirichlet([10, 1, 1, 1])
        else:
            v = rng.dirichlet([1, 10, 1, 1])
        probs.append(BPA.from_singleton_probs(v))
    weights = [variable_weights_uniform(n_classes) for _ in range(L)]
    rels = initial_reliabilities(DEFAULT_NOISE_LEVELS)
    g = hexagon_ring()
    proto = DMaker(gamma=0.5, epsilon=1e-5, max_iters=40, update_reliability=True)
    res = proto.run(probs, rels, weights, g.distance, g.adjacency)
    cen = centralized_maker(probs, weights, rels)
    return res.history_mass, res.history_reliability, cen.pignistic()


def plot_convergence(out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    # -------- Panel (a): 3-agent line graph, mass on theta_1 --------
    hist_m, hist_r, cen_pig = trajectory_3agent_line()
    iters = list(range(len(hist_m)))
    for i in range(3):
        masses = [hist_m[k][i].pignistic()[0] for k in iters]
        axes[0, 0].plot(iters, masses, marker="o", markersize=3,
                        label=f"Agent {i}")
    axes[0, 0].axhline(cen_pig[0], linestyle="--", color="k",
                       label="Centralized MAKER")
    axes[0, 0].set_title("(a) 3-agent line: belief in $\\theta_1$")
    axes[0, 0].set_xlabel("Iteration $k$")
    axes[0, 0].set_ylabel("$p(\\theta_1)$")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, linestyle=":", alpha=0.5)

    # -------- Panel (b): 3-agent line, reliability evolution --------
    for i in range(3):
        rs = [hist_r[k][i] for k in iters]
        axes[0, 1].plot(iters, rs, marker="s", markersize=3, label=f"Agent {i}")
    axes[0, 1].set_title("(b) 3-agent line: reliability $r_i^{(t,k)}$")
    axes[0, 1].set_xlabel("Iteration $k$")
    axes[0, 1].set_ylabel("Reliability")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, linestyle=":", alpha=0.5)
    axes[0, 1].set_ylim(0.0, 1.0)

    # -------- Panel (c): 6-UAV hexagon, all four-class beliefs of UAV 0 --------
    hist_m6, hist_r6, cen_pig6 = trajectory_6uav_hexagon()
    iters6 = list(range(len(hist_m6)))
    class_names = ("car", "truck", "bus", "van")
    pigs0 = np.stack([hist_m6[k][0].pignistic() for k in iters6])
    for c in range(4):
        axes[1, 0].plot(iters6, pigs0[:, c], marker="o", markersize=3,
                        label=f"$p(\\mathrm{{{class_names[c]}}})$")
        axes[1, 0].axhline(cen_pig6[c], linestyle="--", linewidth=0.6,
                           alpha=0.6, color=axes[1, 0].lines[-1].get_color())
    axes[1, 0].set_title("(c) 6-UAV swarm: UAV 0 belief over classes")
    axes[1, 0].set_xlabel("Iteration $k$")
    axes[1, 0].set_ylabel("Pignistic probability")
    axes[1, 0].legend(fontsize=7)
    axes[1, 0].grid(True, linestyle=":", alpha=0.5)
    axes[1, 0].set_ylim(0.0, 1.0)

    # -------- Panel (d): 6-UAV hexagon, all 6 reliability evolutions --------
    for i in range(6):
        rs = [hist_r6[k][i] for k in iters6]
        axes[1, 1].plot(iters6, rs, marker=".", markersize=4, label=f"UAV {i}")
    axes[1, 1].set_title("(d) 6-UAV swarm: reliability evolution")
    axes[1, 1].set_xlabel("Iteration $k$")
    axes[1, 1].set_ylabel("Reliability $r_i$")
    axes[1, 1].legend(fontsize=7, ncol=2)
    axes[1, 1].grid(True, linestyle=":", alpha=0.5)
    axes[1, 1].set_ylim(0.0, 1.0)

    fig.suptitle("D-MAKER convergence and reliability suppression", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_convergence(out / "fig_convergence.pdf")


if __name__ == "__main__":
    main()
