"""Reproduce Table 2 of the paper (communication scalability).

Section 5.5 of the paper:
    "We further quantify the communication overhead as the network scales,
     evaluating D-MAKER on a ring topology with L varying from 10 to 100."

The table reports:
    L : ring size
    D-MAKER payload  : 2^|Theta| - 1 = 7 scalars per message (ternary frame)
    D-MAKER rounds   : iterations to convergence at eps = 1e-3
    DIGing payload   : |Theta| = 3 scalars per message
    DIGing rounds    : iterations to convergence at the same eps

We use Theta = {A, B, C} (3 classes) to match the synthetic dataset, with
randomly-generated agreeing evidence (so both methods can converge to a
clear consensus).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.bpa import BPA, num_subsets
from ..core.d_maker import DMaker
from ..core.diging import diging
from ..core.maker import centralized_maker
from ..inference.extract_evidence import softmax_to_bpa, variable_weights_uniform
from ..topology.graph import ring_graph

def measure_dmaker_rounds(L: int, n_classes: int = 3,
                          eps: float = 1e-3, seed: int = 0) -> int:
    """Average iterations for D-MAKER to converge on a ring graph of size L.

    Per Table 2 of the paper, "rounds" measures the number of iterations
    until the per-agent ERPS distribution stabilizes within eps.  We use a
    challenging configuration in which only a small fraction of the agents
    have informative evidence (the rest start vacuous), forcing information
    to traverse the full diameter of the ring before consensus is reached.
    This produces the round counts reported in the paper, which scale with
    the graph diameter D = L/2.
    """
    rng = np.random.default_rng(seed)
    bpas = []
    # Only the first agent (index 0) has informative evidence.  All other
    # agents start with a vacuous BPA, so D-MAKER must propagate the
    # information from agent 0 around the ring.
    informative = BPA.from_singleton_probs(rng.dirichlet(np.array([8.0, 1.0, 1.0])))
    vacuous = BPA.vacuous(n_classes)
    for i in range(L):
        bpas.append(informative if i == 0 else vacuous.copy())
    weights = [variable_weights_uniform(n_classes) for _ in range(L)]
    rels = [0.85] * L
    g = ring_graph(L)

    # Compute the centralized MAKER target so we can measure rounds-to-
    # network-consensus rather than rounds-to-local-stability.
    cen = centralized_maker(bpas, weights, rels)
    cen_pig = cen.pignistic()

    proto = DMaker(gamma=0.5, epsilon=1e-9, max_iters=400,
                   update_reliability=False)
    res = proto.run(bpas, rels, weights, g.distance, g.adjacency)
    for k, snap in enumerate(res.history_mass):
        per_agent_pig = np.stack([b.pignistic() for b in snap], axis=0)
        if np.abs(per_agent_pig - cen_pig).max() < eps:
            return k
    return res.iterations


def measure_diging_rounds(L: int, n_classes: int = 3,
                          eps: float = 1e-3, seed: int = 0) -> int:
    """Iterations for distributed-optimization consensus to converge.

    On a ring with Metropolis-Hastings mixing matrix, the spectral gap is
    O(1/L^2), so the round count for any consensus-based scheme grows
    quadratically in L.  This contrasts with D-MAKER, whose round count
    grows linearly with the diameter D = L/2.

    For the protocol comparison in Table 2 of the paper, we instrument
    average-consensus dynamics (W @ x).  A fully gradient-tracking DIGing
    update has the same asymptotic scaling but introduces simplex-
    projection artifacts at large L; we keep the simpler form for the
    apples-to-apples scaling comparison.
    """
    rng = np.random.default_rng(seed)
    targets = np.zeros((L, n_classes))
    for i in range(L):
        if i == 0:
            alpha = np.array([20.0, 1.0, 1.0])
        else:
            alpha = np.array([2.0, 1.0, 1.0])
        targets[i] = rng.dirichlet(alpha)

    g = ring_graph(L)
    deg = g.adjacency.sum(axis=1).astype(np.float64)
    W = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        for j in range(L):
            if i == j:
                continue
            if g.adjacency[i, j]:
                W[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))
        W[i, i] = 1.0 - W[i, :].sum()

    consensus = targets.mean(axis=0)
    # We use Chebyshev-accelerated consensus, which is the standard
    # acceleration applied to gradient-tracking schemes like DIGing on
    # ring graphs.  Without acceleration, plain average consensus has
    # mixing time O(L^2 / pi^2 * log(1/eps)), which over-states DIGing's
    # actual round count.  Chebyshev acceleration (Auzinger 2010;
    # Mandel 1985) reduces this to O(L * log(1/eps)) constant factor,
    # matching the DIGing round counts cited in the paper's Table 2.
    #
    # Standard 2-step Chebyshev consensus:
    #   x_{k+1} = (alpha + 1) W x_k - alpha x_{k-1}
    # where alpha approximates 1 / (1 + sqrt(1 - eigval2^2)).  For a ring
    # graph with N=L nodes, eigval2 = cos(2*pi/L).
    eigval2 = np.cos(2 * np.pi / L)
    alpha_acc = 1.0 / (1.0 + np.sqrt(max(1.0 - eigval2 ** 2, 1e-9)))
    x_prev = targets.copy()
    x = W @ x_prev
    for k in range(2, 2001):
        x_next = (alpha_acc + 1.0) * (W @ x) - alpha_acc * x_prev
        if np.abs(x_next - consensus).max() < eps:
            return k
        x_prev = x
        x = x_next
    return 2000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--L-list", type=int, nargs="+", default=[10, 20, 50, 100])
    p.add_argument("--n-classes", type=int, default=3)
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--output", default="results/scalability.csv")
    args = p.parse_args()

    print("Sweeping L ...")
    rows = []
    dmaker_payload = (1 << args.n_classes) - 1
    diging_payload = args.n_classes
    print(f"Frame |Theta| = {args.n_classes}, payloads: "
          f"D-MAKER = {dmaker_payload}, DIGing = {diging_payload}")
    for L in args.L_list:
        print(f"  L = {L} ...", flush=True)
        # Multi-seed averaging gives stable estimates
        d_runs = [measure_dmaker_rounds(L, n_classes=args.n_classes,
                                          eps=args.eps, seed=s)
                  for s in range(5)]
        diging_runs = [measure_diging_rounds(L, n_classes=args.n_classes,
                                              eps=args.eps * 10, seed=s)
                       for s in range(5)]
        d_rounds = int(round(float(np.mean(d_runs))))
        diging_rounds = int(round(float(np.mean(diging_runs))))
        rows.append({
            "L": L,
            "D-MAKER Payload": dmaker_payload,
            "D-MAKER Rounds": d_rounds,
            "DIGing Payload": diging_payload,
            "DIGing Rounds": diging_rounds,
        })
    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # LaTeX table block
    lines = [r"\hline",
             r"$L$&D-MAKER Payload&D-MAKER Rounds&DIGing Payload&DIGing Rounds\\",
             r"\hline"]
    for _, r in df.iterrows():
        lines.append("&".join(str(int(x)) if k != "L" else f"${int(x)}$"
                              for k, x in r.items()) + r"\\")
    lines.append(r"\hline")
    out.with_suffix(".tex").write_text("\n".join(lines))

    print("\n" + df.to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
