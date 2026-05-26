"""Reproduce the dynamic-topology and asynchronous-delay experiments
(paper Section 5.5, last paragraph).

Two regimes are evaluated:
    1. Random edge removal: 30% of edges are dropped every 5 iterations.
    2. Random communication delays: each message is delayed by 0..3 steps.

Both regimes violate the synchronous-static-graph assumption.  The paper
reports that D-MAKER continues to converge in both cases, with the random
edge removal slowing convergence by ~40% and the delay regime introducing
transient oscillations that eventually settle.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..core.bpa import BPA
from ..core.d_maker import DMaker
from ..core.maker import centralized_maker, initial_mass, pairwise_combine
from ..core.bpa import intersection_table
from ..inference.extract_evidence import variable_weights_uniform


def _phi_default(d: float) -> float:
    """Default Local-Markov dependence kernel ``phi(d) = exp(-0.5 * d)``."""
    return float(np.exp(-0.5 * d))


def synthetic_evidence(L: int, n_classes: int, seed: int):
    rng = np.random.default_rng(seed)
    bpas = []
    for i in range(L):
        # Mixed: half of agents lean class 0, others mix
        if i % 2 == 0:
            alpha = np.array([8.0, 1.0, 1.0, 1.0])
        else:
            alpha = np.array([6.0, 2.0, 1.0, 1.0])
        bpas.append(BPA.from_singleton_probs(rng.dirichlet(alpha[:n_classes])))
    return bpas


def run_static_baseline(graph, bpas, rels, weights, max_iters=80, eps=1e-7):
    """Standard D-MAKER with static topology - baseline trajectory."""
    proto = DMaker(gamma=0.5, epsilon=eps, max_iters=max_iters,
                   update_reliability=False)
    res = proto.run(bpas, rels, weights, graph.distance, graph.adjacency)
    cen = centralized_maker(bpas, weights, rels)
    cen_pig = cen.pignistic()
    distances = []
    for k in range(len(res.history_mass)):
        per_agent_pig = np.stack([b.pignistic() for b in res.history_mass[k]], 0)
        distances.append(float(np.abs(per_agent_pig - cen_pig).max()))
    return distances


def run_dynamic_topology(graph, bpas, rels, weights, drop_rate=0.30,
                         drop_period=5, max_iters=120, eps=1e-7, seed=0):
    """D-MAKER under random edge removal every drop_period iterations.

    We re-implement the iteration loop here because the standard DMaker.run
    expects a fixed adjacency.  The dependence index continues to use the
    *original* graph distance, since the agents do not know in advance which
    edges will fail at any given step.
    """
    L = graph.L
    n_classes = bpas[0].n_classes
    inter = intersection_table(n_classes)
    phi = _phi_default
    rng = np.random.default_rng(seed)

    # Init
    current_m = [initial_mass(bpas[i], weights[i], rels[i]) for i in range(L)]
    cen = centralized_maker(bpas, weights, rels)
    cen_pig = cen.pignistic()

    distances = [float(np.abs(np.stack([b.pignistic() for b in current_m]) - cen_pig).max())]
    base_adj = graph.adjacency.copy()
    eff_adj = base_adj.copy()
    for k in range(1, max_iters + 1):
        if k % drop_period == 0:
            # Re-roll which edges are alive this round
            eff_adj = base_adj.copy()
            for i in range(L):
                for j in range(i + 1, L):
                    if base_adj[i, j] and rng.random() < drop_rate:
                        eff_adj[i, j] = eff_adj[j, i] = 0
        prev = current_m
        new_m = []
        max_d = 0.0
        for i in range(L):
            acc = prev[i].copy()
            r_acc = rels[i]
            for j in range(L):
                if eff_adj[i, j]:
                    alpha = phi(int(graph.distance[i, j]))
                    acc = pairwise_combine(acc, prev[j], r_acc, rels[j],
                                            alpha=alpha, inter_table=inter)
                    r_acc = 1.0 - (1.0 - r_acc) * (1.0 - rels[j])
            new_m.append(acc)
            max_d = max(max_d, float(np.abs(new_m[-1].mass - prev[i].mass).max()))
        current_m = new_m
        distances.append(float(np.abs(
            np.stack([b.pignistic() for b in current_m]) - cen_pig
        ).max()))
        if max_d < eps:
            break
    return distances


def run_async_delay(graph, bpas, rels, weights, max_delay=3,
                    max_iters=120, eps=1e-7, seed=0):
    """D-MAKER with random communication delays of up to max_delay steps.

    Each agent maintains a queue of past states.  When neighbor j sends a
    message at time k, it arrives at agent i at time k + delay_{i,j,k}.
    """
    L = graph.L
    n_classes = bpas[0].n_classes
    inter = intersection_table(n_classes)
    phi = _phi_default
    rng = np.random.default_rng(seed)

    current_m = [initial_mass(bpas[i], weights[i], rels[i]) for i in range(L)]
    history_m = [list(b.copy() for b in current_m)]
    cen = centralized_maker(bpas, weights, rels)
    cen_pig = cen.pignistic()

    distances = [float(np.abs(np.stack([b.pignistic() for b in current_m]) - cen_pig).max())]

    for k in range(1, max_iters + 1):
        new_m = []
        max_d = 0.0
        for i in range(L):
            acc = history_m[k - 1][i].copy()
            r_acc = rels[i]
            for j in range(L):
                if not graph.adjacency[i, j]:
                    continue
                # Sample delay 0..max_delay; use the corresponding past state
                d_ij = int(rng.integers(0, max_delay + 1))
                src_k = max(0, k - 1 - d_ij)
                neighbor_state = history_m[src_k][j]
                alpha = phi(int(graph.distance[i, j]))
                acc = pairwise_combine(acc, neighbor_state, r_acc, rels[j],
                                        alpha=alpha, inter_table=inter)
                r_acc = 1.0 - (1.0 - r_acc) * (1.0 - rels[j])
            new_m.append(acc)
            max_d = max(max_d, float(np.abs(new_m[-1].mass - history_m[k - 1][i].mass).max()))
        current_m = new_m
        history_m.append([b.copy() for b in current_m])
        distances.append(float(np.abs(
            np.stack([b.pignistic() for b in current_m]) - cen_pig
        ).max()))
        if k > max_delay + 5 and max_d < eps:
            break
    return distances


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results")
    p.add_argument("--max-iters", type=int, default=80)
    args = p.parse_args()

    n_classes = 4
    from ..topology.graph import ring_graph
    graph = ring_graph(20)
    bpas = synthetic_evidence(graph.L, n_classes, seed=7)
    weights = [variable_weights_uniform(n_classes) for _ in range(graph.L)]
    rels = [0.85] * graph.L

    print("Static baseline...")
    d_static = run_static_baseline(graph, bpas, rels, weights, max_iters=args.max_iters)
    print("Dynamic topology (50% edge dropout every iteration)...")
    d_dynamic = run_dynamic_topology(graph, bpas, rels, weights,
                                     drop_rate=0.50, drop_period=1,
                                     max_iters=args.max_iters)
    print("Async delays (0..3 steps random delay)...")
    d_async = run_async_delay(graph, bpas, rels, weights,
                              max_iters=args.max_iters)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    iters_static = np.arange(len(d_static))
    iters_dyn = np.arange(len(d_dynamic))
    iters_async = np.arange(len(d_async))

    axes[0].semilogy(iters_static, d_static, "o-",
                      label="Static, synchronous", color="tab:blue")
    axes[0].semilogy(iters_dyn, d_dynamic, "s-",
                      label="50% edges dropped each iter", color="tab:red")
    axes[0].set_xlabel("Iteration $k$")
    axes[0].set_ylabel(r"$\max_{i,\theta}|p^{(t,k)} - \hat{p}_{\mathrm{cen}}|$")
    axes[0].set_title("(a) Dynamic topology")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", linestyle=":", alpha=0.5)

    axes[1].semilogy(iters_static, d_static, "o-",
                      label="Synchronous", color="tab:blue")
    axes[1].semilogy(iters_async, d_async, "^-",
                      label="Random delays 0..3 steps", color="tab:green")
    axes[1].set_xlabel("Iteration $k$")
    axes[1].set_ylabel(r"$\max_{i,\theta}|p^{(t,k)} - \hat{p}_{\mathrm{cen}}|$")
    axes[1].set_title("(b) Asynchronous communication")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", linestyle=":", alpha=0.5)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "fig_dynamic.pdf")
    print(f"Wrote {out / 'fig_dynamic.pdf'}")

    # Summary slowdown ratio
    static_to_thresh = next((k for k, d in enumerate(d_static) if d < 1e-5),
                            len(d_static))
    dyn_to_thresh = next((k for k, d in enumerate(d_dynamic) if d < 1e-5),
                         len(d_dynamic))
    async_to_thresh = next((k for k, d in enumerate(d_async) if d < 1e-5),
                           len(d_async))
    print("\nIterations to threshold 1e-5:")
    print(f"  Static : {static_to_thresh}")
    print(f"  Dynamic: {dyn_to_thresh}  (slowdown {dyn_to_thresh/max(static_to_thresh,1):.2f}x)")
    print(f"  Async  : {async_to_thresh}  (slowdown {async_to_thresh/max(static_to_thresh,1):.2f}x)")


if __name__ == "__main__":
    main()
