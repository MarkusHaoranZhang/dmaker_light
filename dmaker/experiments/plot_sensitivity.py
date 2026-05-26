"""Reproduce Figure 7 of the paper: D-MAKER sensitivity to gamma and epsilon.

Section 5.5 of the paper:
    "Figure 7 shows that D-MAKER's accuracy is stable for gamma in [0.2, 1.0]
     and for epsilon <= 1e-2.  Performance degrades only at extreme values."
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import N_CLASSES
from ..core.d_maker import DMaker
from ..eval.metrics import accuracy
from ..inference.extract_evidence import softmax_to_bpa, variable_weights_uniform
from ..inference.reliability import DEFAULT_NOISE_LEVELS, initial_reliabilities
from ..topology.graph import hexagon_ring
from ..topology.jamming import default_uav_jamming
from .dry_run import synthesize_softmaxes


def run_dmaker_with_params(sm, lb, gamma: float, eps: float,
                           n_seeds: int = 5, n_targets: int = 100) -> float:
    """Compute mean accuracy across seeds for a given (gamma, eps)."""
    L = sm.shape[1]
    graph = hexagon_ring()
    jam = default_uav_jamming()
    rels0 = jam.degrade_reliability(initial_reliabilities(DEFAULT_NOISE_LEVELS))
    weights = [variable_weights_uniform(N_CLASSES) for _ in range(L)]
    accs = []
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        idx = rng.permutation(sm.shape[0])[:n_targets]
        preds = []
        for t in idx:
            base_bpas = [softmax_to_bpa(sm[t, i]) for i in range(L)]
            bpas = jam.transmit(base_bpas, rng)
            proto = DMaker(gamma=gamma, epsilon=eps, max_iters=200,
                           update_reliability=True)
            res = proto.run(bpas, rels0, weights, graph.distance, graph.adjacency)
            pigs = np.stack([b.pignistic() for b in res.final_bpa], 0)
            preds.append(int(np.argmax(pigs.mean(0))))
        accs.append(accuracy(np.array(lb)[idx], np.array(preds)))
    return float(np.mean(accs))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--targets", type=int, default=100)
    p.add_argument("--difficulty", type=float, default=7.0)
    args = p.parse_args()

    sm, lb = synthesize_softmaxes(
        n_targets=args.targets * 2,
        noise_levels=DEFAULT_NOISE_LEVELS,
        seed=0,
        difficulty=args.difficulty,
    )

    gammas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    eps_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]

    print("Sweeping gamma (eps = 1e-3) ...")
    acc_gamma = [run_dmaker_with_params(sm, lb, g, 1e-3, args.seeds, args.targets)
                 for g in gammas]
    print("Sweeping epsilon (gamma = 0.5) ...")
    acc_eps = [run_dmaker_with_params(sm, lb, 0.5, e, args.seeds, args.targets)
               for e in eps_list]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"gamma": gammas, "accuracy": acc_gamma}).to_csv(
        out / "sensitivity_gamma.csv", index=False)
    pd.DataFrame({"epsilon": eps_list, "accuracy": acc_eps}).to_csv(
        out / "sensitivity_epsilon.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(gammas, acc_gamma, "o-", color="tab:blue")
    axes[0].set_xlabel(r"Dependence decay $\gamma$")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title(r"(a) Sensitivity to $\gamma$")
    axes[0].set_xscale("log")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].axvspan(0.2, 1.0, color="tab:green", alpha=0.1, label="paper's stable range")
    axes[0].legend(fontsize=8)

    axes[1].plot(eps_list, acc_eps, "s-", color="tab:orange")
    axes[1].set_xlabel(r"Convergence threshold $\varepsilon$")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(r"(b) Sensitivity to $\varepsilon$")
    axes[1].set_xscale("log")
    axes[1].invert_xaxis()
    axes[1].grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out / "fig_sensitivity.pdf")
    print(f"Wrote {out / 'fig_sensitivity.pdf'}")


if __name__ == "__main__":
    main()
