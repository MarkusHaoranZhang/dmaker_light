"""Reproduce the synthetic-dataset row of Table 4 (paper Section 5.1.1, row 1).

Setup:
    * L = 8 agents on a ring graph (diameter 4).
    * Frame of discernment Theta = {A, B, C}.
    * 5 high-reliability agents, 2 low-reliability, 1 conflicting (paper recipe).
    * 50 trials x 10 timesteps = 500 samples.
    * Conflicting agent (#7) is the "intentionally corrupted" target for the
      Conflict Traceability metric.

Methods compared: same six as the UAV swarm experiment.  The fusion code is
shared verbatim across datasets; only the data source and topology change.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..core.bayesian_filter import bayesian_consensus
from ..core.d_maker import DMaker
from ..core.dempster_consensus import dempster_consensus
from ..core.diging import diging
from ..core.maker import centralized_maker
from ..core.majority_vote import majority_vote
from ..datasets.synthetic import (
    N_AGENTS,
    N_CLASSES,
    generate_dataset,
    reliability_priors,
)
from ..eval.metrics import (
    accuracy,
    brier_score,
    conflict_traceability,
    log_likelihood,
    macro_f1,
    weight_reliability_separation,
)
from ..eval.stats import wilcoxon_compare
from ..inference.extract_evidence import softmax_to_bpa, variable_weights_uniform
from ..topology.graph import ring_graph


def _fmt_cell(x) -> str:
    """Format a numeric cell for the LaTeX table; render NaN as ``N/A``."""
    return "N/A" if pd.isna(x) else f"{x:.3f}"


@dataclass
class TrialOutput:
    method: str
    pred: np.ndarray
    probs: np.ndarray
    final_reliabilities: np.ndarray
    iterations: List[int]


def _run_one_target(softmax_vec, weights, rels, graph, methods_out, label):
    L = softmax_vec.shape[0]
    bpas = [softmax_to_bpa(softmax_vec[i]) for i in range(L)]

    # Centralized MAKER
    cen = centralized_maker(bpas, weights, rels)
    p = cen.pignistic()
    methods_out["Centralized MAKER"]["pred"].append(int(np.argmax(p)))
    methods_out["Centralized MAKER"]["probs"].append(p)
    methods_out["Centralized MAKER"]["rel"].append(np.array(rels))
    methods_out["Centralized MAKER"]["iters"].append(1)
    methods_out["Centralized MAKER"]["labels"].append(int(label))

    # D-MAKER
    proto = DMaker(gamma=0.5, epsilon=1e-3, max_iters=200,
                   update_reliability=True)
    res = proto.run(bpas, rels, weights, graph.distance, graph.adjacency)
    pigs = np.stack([b.pignistic() for b in res.final_bpa], 0).mean(0)
    methods_out["D-MAKER"]["pred"].append(int(np.argmax(pigs)))
    methods_out["D-MAKER"]["probs"].append(pigs)
    methods_out["D-MAKER"]["rel"].append(np.array(res.history_reliability[-1]))
    methods_out["D-MAKER"]["iters"].append(res.iterations)
    methods_out["D-MAKER"]["labels"].append(int(label))

    # Dempster + Consensus
    out = dempster_consensus(bpas, adjacency=graph.adjacency)
    p = np.stack([b.pignistic() for b in out], 0).mean(0)
    methods_out["Dempster + Consensus"]["pred"].append(int(np.argmax(p)))
    methods_out["Dempster + Consensus"]["probs"].append(p)
    methods_out["Dempster + Consensus"]["rel"].append(np.full(L, np.nan))
    methods_out["Dempster + Consensus"]["iters"].append(0)
    methods_out["Dempster + Consensus"]["labels"].append(int(label))

    # DIGing
    targets = np.stack([b.pignistic() for b in bpas], axis=0)
    out = diging(targets=targets, adjacency=graph.adjacency, step_size=0.05,
                 weights=np.array(rels))
    p = out.mean(0)
    methods_out["Gradient tracking (DIGing)"]["pred"].append(int(np.argmax(p)))
    methods_out["Gradient tracking (DIGing)"]["probs"].append(p)
    methods_out["Gradient tracking (DIGing)"]["rel"].append(np.full(L, np.nan))
    methods_out["Gradient tracking (DIGing)"]["iters"].append(0)
    methods_out["Gradient tracking (DIGing)"]["labels"].append(int(label))

    # Bayesian filter
    out = bayesian_consensus(bpas, graph.adjacency, process_noise=0.1)
    p = np.stack(out, 0).mean(0)
    methods_out["Bayesian filtering"]["pred"].append(int(np.argmax(p)))
    methods_out["Bayesian filtering"]["probs"].append(p)
    methods_out["Bayesian filtering"]["rel"].append(np.full(L, np.nan))
    methods_out["Bayesian filtering"]["iters"].append(0)
    methods_out["Bayesian filtering"]["labels"].append(int(label))

    # Majority voting
    votes = majority_vote(bpas)
    p = votes / votes.sum()
    methods_out["Majority voting"]["pred"].append(int(np.argmax(p)))
    methods_out["Majority voting"]["probs"].append(p)
    methods_out["Majority voting"]["rel"].append(np.full(L, np.nan))
    methods_out["Majority voting"]["iters"].append(0)
    methods_out["Majority voting"]["labels"].append(int(label))


def run_experiment(
    n_trials: int,
    n_timesteps: int,
    seed_base: int,
) -> Dict[str, TrialOutput]:
    """Run all 6 methods on 50 trials of the synthetic L=8 dataset."""
    softmaxes, labels, types = generate_dataset(
        n_trials=n_trials, n_timesteps=n_timesteps, seed=seed_base,
    )
    L = softmaxes.shape[1]
    graph = ring_graph(L)
    rels = reliability_priors(types)
    weights = [variable_weights_uniform(N_CLASSES) for _ in range(L)]

    methods = [
        "Centralized MAKER", "D-MAKER", "Dempster + Consensus",
        "Gradient tracking (DIGing)", "Bayesian filtering", "Majority voting",
    ]
    storage = {m: {"pred": [], "probs": [], "rel": [], "iters": [], "labels": []}
               for m in methods}

    for t in range(softmaxes.shape[0]):
        _run_one_target(softmaxes[t], weights, rels, graph, storage,
                        label=int(labels[t]))

    out = {}
    for m in methods:
        out[m] = TrialOutput(
            method=m,
            pred=np.array(storage[m]["pred"]),
            probs=np.stack(storage[m]["probs"], 0),
            final_reliabilities=np.stack(storage[m]["rel"], 0),
            iterations=storage[m]["iters"],
        )
    out["__labels__"] = TrialOutput("labels", np.array(storage[methods[0]]["labels"]),
                                    np.zeros((1, 1)), np.zeros((1, 1)), [])
    out["__types__"] = types  # type: ignore
    return out


def summarize(results, types) -> pd.DataFrame:
    labels = results["__labels__"].pred
    n_total = len(labels)
    gt_rel = np.array(reliability_priors(types))
    corrupted_agents = [i for i, t in enumerate(types) if t == "conflict"]

    # Per-trial seed slicing: 50 trials x 10 timesteps -> seed_size = 10
    seed_size = 10

    rows = []
    for method, r in results.items():
        if method in ("__labels__", "__types__"):
            continue
        acc = accuracy(labels, r.pred)
        f1 = macro_f1(labels, r.pred, n_classes=N_CLASSES)
        brier = brier_score(labels, r.probs)
        ll = log_likelihood(labels, r.probs)
        if np.isnan(r.final_reliabilities).all():
            wr = float("nan")
            tr = float("nan")
        else:
            ground = np.tile(gt_rel, (r.final_reliabilities.shape[0], 1))
            wr = weight_reliability_separation(r.final_reliabilities, ground)
            tr = conflict_traceability(r.final_reliabilities, corrupted_agents)

        # Per-seed std
        per_acc, per_f1, per_brier, per_wr, per_tr = [], [], [], [], []
        n_seeds = n_total // seed_size
        for s in range(n_seeds):
            slc = slice(s * seed_size, (s + 1) * seed_size)
            per_acc.append(accuracy(labels[slc], r.pred[slc]))
            per_f1.append(macro_f1(labels[slc], r.pred[slc], n_classes=N_CLASSES))
            per_brier.append(brier_score(labels[slc], r.probs[slc]))
            if not np.isnan(r.final_reliabilities).all():
                per_wr.append(weight_reliability_separation(
                    r.final_reliabilities[slc], ground[slc]))
                per_tr.append(conflict_traceability(
                    r.final_reliabilities[slc], corrupted_agents))

        rows.append({
            "method": method,
            "accuracy": acc, "accuracy_std": float(np.std(per_acc)),
            "f1": f1, "f1_std": float(np.std(per_f1)),
            "brier": brier, "brier_std": float(np.std(per_brier)),
            "log_likelihood": ll,
            "wr_separation": wr,
            "wr_separation_std": float(np.std(per_wr)) if per_wr else float("nan"),
            "traceability": tr,
            "traceability_std": float(np.std(per_tr)) if per_tr else float("nan"),
            "mean_iters": float(np.mean(r.iterations)) if r.iterations else 0.0,
        })
    return pd.DataFrame(rows)


def render_table_block(df: pd.DataFrame) -> str:
    df = df.set_index("method")
    order = ["Centralized MAKER", "D-MAKER", "Dempster + Consensus",
             "Gradient tracking (DIGing)", "Bayesian filtering", "Majority voting"]
    df = df.reindex(order)
    pretty = {
        "D-MAKER": r"\textbf{D-MAKER}",
        "Centralized MAKER": "Centralized MAKER",
        "Dempster + Consensus": "Dempster + Consensus",
        "Gradient tracking (DIGing)": "Gradient tracking (DIGing)",
        "Bayesian filtering": "Bayesian filtering",
        "Majority voting": "Majority voting",
    }
    fmt = _fmt_cell
    lines = [r"\multicolumn{6}{c}{Synthetic dataset}\\", r"\hline"]
    for m in order:
        row = df.loc[m]
        cells = [pretty[m], fmt(row["accuracy"]), fmt(row["f1"]),
                 fmt(row["brier"]), fmt(row["wr_separation"]),
                 fmt(row["traceability"])]
        if m == "D-MAKER":
            cells = [cells[0]] + [r"$\mathbf{" + c + r"}$" if c != "N/A" else c
                                  for c in cells[1:]]
        lines.append("&".join(cells) + r"\\")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=50,
                   help="Independent trials (paper: 50)")
    p.add_argument("--timesteps", type=int, default=10,
                   help="Time steps per trial (paper: 10)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="results/synthetic.csv")
    args = p.parse_args()

    print(f"Generating {args.trials} trials x {args.timesteps} timesteps "
          f"= {args.trials * args.timesteps} samples on L={N_AGENTS} ring graph")
    results = run_experiment(args.trials, args.timesteps, args.seed)
    df = summarize(results, results["__types__"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    table_path = out.with_name("table4_synthetic.tex")
    table_path.write_text(render_table_block(df))

    # Wilcoxon
    sig_rows = []
    ref_correct = (results["D-MAKER"].pred == results["__labels__"].pred).astype(np.float64)
    for m in df["method"]:
        if m in ("D-MAKER", "Centralized MAKER"):
            continue
        oc = (results[m].pred == results["__labels__"].pred).astype(np.float64)
        pv, sig = wilcoxon_compare(ref_correct, oc, alpha=0.05)
        sig_rows.append({"reference": "D-MAKER", "compared_against": m,
                         "p_value": pv, "significant_at_0.05": sig})
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(out.with_name(out.stem + "_wilcoxon.csv"), index=False)

    print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nWilcoxon (D-MAKER vs distributed baselines):")
    print(sig_df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nWrote {out}")
    print(f"Wrote {table_path}")


if __name__ == "__main__":
    main()
