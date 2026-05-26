"""Reproduce the ablation study in Table 3 of the paper.

Section 5.3 ablates four components of D-MAKER:
    (i)   no reliability distinction (r_i^{(t)} = 1 for all)
    (ii)  no dependence modeling     (alpha = 1)
    (iii) no residual support        (1-r_i mass put on Theta singletons)
    (iv)  algebraic averaging        (replace conjunctive combination)

We rerun the UAV swarm experiment with each variant and report Brier score
and Conflict Traceability, mirroring the layout of Table 3.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

from ..config import N_CLASSES
from ..core.bpa import BPA, full_frame_mask, num_subsets
from ..core.d_maker import DMaker
from ..core.maker import initial_mass
from ..eval.metrics import (
    brier_score,
    conflict_traceability,
    weight_reliability_separation,
)
from ..eval.stats import wilcoxon_compare
from ..inference.extract_evidence import softmax_to_bpa, variable_weights_uniform
from ..inference.reliability import DEFAULT_NOISE_LEVELS, initial_reliabilities
from ..topology.graph import hexagon_ring
from ..topology.jamming import default_uav_jamming
from .dry_run import synthesize_softmaxes


# -------------------------------------------------------------------------- #
# D-MAKER variants for ablation
# -------------------------------------------------------------------------- #
def _initial_mass_no_residual(bpa: BPA, weights: np.ndarray, r: float) -> BPA:
    """Variant (iii): assign (1-r) uniformly to singletons instead of Theta."""
    n = bpa.n_classes
    weighted = weights * bpa.mass
    s = float(weighted.sum())
    omega = 1.0 / (s + (1.0 - r) + 1e-12)
    m = np.zeros(num_subsets(n), dtype=np.float64)
    m[:] = omega * weighted
    # Distribute (1-r) uniformly across singletons
    extra = omega * (1.0 - r) / n
    for k in range(n):
        m[1 << k] += extra
    return BPA(n, m).normalized()


def _algebraic_average_fusion(bpas: List[BPA]) -> np.ndarray:
    """Variant (iv): plain mean of pignistic distributions."""
    pigs = np.stack([b.pignistic() for b in bpas], axis=0)
    return pigs.mean(0)


def _run_full_dmaker(bpas, rels, weights, graph) -> tuple[np.ndarray, np.ndarray]:
    proto = DMaker(gamma=0.5, epsilon=1e-3, max_iters=100, update_reliability=True)
    res = proto.run(bpas, rels, weights, graph.distance, graph.adjacency)
    pigs = np.stack([b.pignistic() for b in res.final_bpa], 0)
    return pigs.mean(0), np.array(res.history_reliability[-1])


def _run_no_reliability(bpas, rels, weights, graph):
    forced_rels = [0.99] * len(rels)  # r ~ 1 disables the reliability discount
    proto = DMaker(gamma=0.5, epsilon=1e-3, max_iters=100, update_reliability=False)
    res = proto.run(bpas, forced_rels, weights, graph.distance, graph.adjacency)
    pigs = np.stack([b.pignistic() for b in res.final_bpa], 0)
    return pigs.mean(0), np.array(res.history_reliability[-1])


def _run_no_dependence(bpas, rels, weights, graph):
    # Disable dependence by using gamma=0 (i.e. phi(d)=1 everywhere)
    proto = DMaker(gamma=0.0, epsilon=1e-3, max_iters=100, update_reliability=True)
    res = proto.run(bpas, rels, weights, graph.distance, graph.adjacency)
    pigs = np.stack([b.pignistic() for b in res.final_bpa], 0)
    return pigs.mean(0), np.array(res.history_reliability[-1])


def _run_no_residual(bpas, rels, weights, graph):
    """Replace the initial-mass operator so (1-r) goes to singletons."""
    # Patch: precompute the modified initial mass and run a single iteration
    # of pairwise combination across the network using monkey-patching is
    # error-prone, so we re-implement the relevant bits here directly.
    from ..core.maker import pairwise_combine
    from ..core.bpa import intersection_table
    L = len(bpas)
    inter = intersection_table(N_CLASSES)
    m0 = [_initial_mass_no_residual(bpas[i], weights[i], rels[i]) for i in range(L)]
    current = m0
    current_r = list(map(float, rels))
    history_r = [list(current_r)]
    for k in range(50):
        prev = current
        prev_r = list(current_r)
        new_m = []
        new_r = []
        max_d = 0.0
        for i in range(L):
            acc = prev[i].copy()
            r_acc = prev_r[i]
            for j in range(L):
                if graph.adjacency[i, j]:
                    alpha = float(np.exp(-0.5 * graph.distance[i, j]))
                    acc = pairwise_combine(acc, prev[j], r_acc, prev_r[j],
                                           alpha=alpha, inter_table=inter)
                    r_acc = 1.0 - (1.0 - r_acc) * (1.0 - prev_r[j])
            new_m.append(acc)
            # Reliability re-estimation as in DMaker
            from ..core.d_maker import DMaker as _DM
            new_r.append(_DM._reliability_from_consistency(
                prev[i], [prev[j] for j in range(L) if graph.adjacency[i, j]],
                prev_r[i],
            ))
            max_d = max(max_d, float(np.abs(new_m[i].mass - prev[i].mass).max()))
        current = new_m
        current_r = new_r
        history_r.append(list(current_r))
        if max_d < 1e-3:
            break
    pigs = np.stack([b.pignistic() for b in current], 0)
    return pigs.mean(0), np.array(history_r[-1])


def _run_algebraic(bpas, rels, weights, graph):
    """Variant (iv): replace conjunctive combination with simple averaging."""
    # No reliability mechanism is meaningful here; report uniform NaNs to
    # signal missing W-R Separation in summary.
    return _algebraic_average_fusion(bpas), np.full(len(bpas), np.nan)


# -------------------------------------------------------------------------- #
# Driver
# -------------------------------------------------------------------------- #
@dataclass
class AblationConfig:
    n_seeds: int = 30
    targets_per_seed: int = 200
    difficulty: float = 7.0


def run_ablation(cfg: AblationConfig) -> pd.DataFrame:
    sm, lb = synthesize_softmaxes(
        n_targets=cfg.targets_per_seed * 3,
        noise_levels=DEFAULT_NOISE_LEVELS,
        seed=0,
        difficulty=cfg.difficulty,
    )
    L = sm.shape[1]
    graph = hexagon_ring()
    jam = default_uav_jamming()
    rels0 = jam.degrade_reliability(initial_reliabilities(DEFAULT_NOISE_LEVELS))
    weights = [variable_weights_uniform(N_CLASSES) for _ in range(L)]

    variants: Dict[str, Callable] = {
        "Full D-MAKER": _run_full_dmaker,
        "w/o reliability distinction": _run_no_reliability,
        "w/o dependence modeling": _run_no_dependence,
        "w/o residual support": _run_no_residual,
        "Algebraic averaging": _run_algebraic,
    }

    storage: Dict[str, dict] = {v: {"probs": [], "preds": [], "rels": [], "labels": []}
                                for v in variants}
    for s in range(cfg.n_seeds):
        rng = np.random.default_rng(s)
        idx = rng.permutation(sm.shape[0])[:cfg.targets_per_seed]
        for t in idx:
            base_bpas = [softmax_to_bpa(sm[t, i]) for i in range(L)]
            bpas = jam.transmit(base_bpas, rng)
            for name, fn in variants.items():
                p, r = fn(bpas, rels0, weights, graph)
                storage[name]["probs"].append(p)
                storage[name]["preds"].append(int(np.argmax(p)))
                storage[name]["rels"].append(r)
                storage[name]["labels"].append(int(lb[t]))

    rows = []
    for name, st in storage.items():
        probs = np.stack(st["probs"], 0)
        preds = np.array(st["preds"])
        labels = np.array(st["labels"])
        rels_mat = np.stack(st["rels"], 0)

        brier = brier_score(labels, probs)
        if np.isnan(rels_mat).all():
            traceab = float("nan")
        else:
            traceab = conflict_traceability(rels_mat, jam.jammed_agents)

        # Compute std across seeds for Brier (paper reports +/- one std)
        per_seed_brier = []
        per_seed_trace = []
        n = cfg.targets_per_seed
        for s in range(cfg.n_seeds):
            slc = slice(s * n, (s + 1) * n)
            per_seed_brier.append(brier_score(labels[slc], probs[slc]))
            if not np.isnan(rels_mat).all():
                per_seed_trace.append(conflict_traceability(rels_mat[slc], jam.jammed_agents))
        rows.append({
            "variant": name,
            "brier_mean": np.mean(per_seed_brier),
            "brier_std": np.std(per_seed_brier),
            "traceability": np.mean(per_seed_trace) if per_seed_trace else float("nan"),
        })
    return pd.DataFrame(rows)


def render_table(df: pd.DataFrame) -> str:
    df = df.set_index("variant")
    order = [
        "Full D-MAKER",
        "w/o reliability distinction",
        "w/o dependence modeling",
        "w/o residual support",
        "Algebraic averaging",
    ]
    df = df.reindex(order)
    lines = [r"\hline", r"Method&Brier Score&Conflict Traceability\\", r"\hline"]
    for v in order:
        row = df.loc[v]
        brier_str = f"${row['brier_mean']:.2f}\\pm{row['brier_std']:.2f}$"
        if pd.isna(row["traceability"]):
            tr_str = "N/A"
        else:
            tr_str = f"{int(round(100 * row['traceability']))}\\%"
        cells = [v, brier_str, tr_str]
        lines.append("&".join(cells) + r"\\")
    lines.append(r"\hline")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--targets", type=int, default=200)
    p.add_argument("--difficulty", type=float, default=7.0)
    p.add_argument("--output", default="results/ablation.csv")
    args = p.parse_args()
    cfg = AblationConfig(n_seeds=args.seeds,
                         targets_per_seed=args.targets,
                         difficulty=args.difficulty)
    df = run_ablation(cfg)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    table = render_table(df)
    out.with_suffix(".tex").write_text(table)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n" + table)
    print(f"\nWrote {out} and {out.with_suffix('.tex')}")


if __name__ == "__main__":
    main()
