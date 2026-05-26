"""Reproduce Table 4 (UAV swarm rows) of the D-MAKER paper.

This script orchestrates the entire experiment:

    1. Loads the 6 fine-tuned ResNet-18 checkpoints (one per UAV).
    2. For each test target, runs all 6 classifiers, converts softmaxes
       into BPAs, applies jamming on UAVs #4 and #5.
    3. Runs each fusion method (D-MAKER + 5 baselines) and the centralized
       MAKER upper bound.
    4. Computes accuracy / F1 / Brier / W-R Separation / Conflict
       Traceability across 30 random seeds.
    5. Performs Wilcoxon signed-rank tests at alpha = 0.05.
    6. Writes a CSV that ``plot_results.py`` consumes to render Table 4.

Usage:
    python -m experiments.run_uav_swarm \\
        --checkpoints checkpoints/ \\
        --seeds 30 \\
        --output results/uav_swarm.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from ..config import DEFAULT_NUM_UAVS, N_CLASSES
from ..core.bpa import BPA, full_frame_mask
from ..core.bayesian_filter import bayesian_consensus
from ..core.d_maker import DMaker
from ..core.dempster_consensus import dempster_consensus
from ..core.diging import diging
from ..core.maker import centralized_maker
from ..core.majority_vote import majority_vote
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
from ..inference.reliability import DEFAULT_NOISE_LEVELS, initial_reliabilities
from ..topology.graph import hexagon_ring
from ..topology.jamming import default_uav_jamming

# torch + the data loader are only needed when --checkpoints is provided
# (real ResNet-18 inference path).  ``dry_run.py`` skips this entirely.
try:
    import torch  # type: ignore
    from torch.utils.data import DataLoader  # type: ignore
    from tqdm import tqdm
    from ..train.data_loader import build_uav_datasets
    from ..train.train_resnet18 import make_resnet18
    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _TORCH_AVAILABLE = False

    class _NoTqdm:
        def __call__(self, x, **kw):
            return x
    tqdm = _NoTqdm()  # type: ignore


# ============================================================================ #
# Inference
# ============================================================================ #
@dataclass
class TrialOutput:
    """Aggregated per-trial outputs for a single fusion method."""

    method: str
    pred: np.ndarray              # (N,) class predictions
    probs: np.ndarray             # (N, n_classes) singleton probabilities
    final_reliabilities: np.ndarray  # (N, L) per-trial reliability estimates
    iterations: List[int] = field(default_factory=list)


def load_classifiers(
    ckpt_dir: Path,
    device,
):
    """Load the 6 ResNet-18 checkpoints in UAV order."""
    if not _TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is not available. Run experiments.dry_run instead, or "
            "install a torchvision-free PyTorch (see "
            "train/resnet.py).")
    summary_path = ckpt_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Could not find {summary_path}. Run train_resnet18.py first."
        )
    summary = json.loads(summary_path.read_text())
    summary.sort(key=lambda d: d["uav"])
    models = []
    for entry in summary:
        m = make_resnet18(n_classes=N_CLASSES, pretrained=False)
        sd = torch.load(entry["checkpoint"], map_location=device)["state_dict"]
        m.load_state_dict(sd)
        m.eval().to(device)
        models.append(m)
    return models


@torch.no_grad()
def collect_softmaxes(
    models: Sequence,
    data_root: Path,
    device,
    batch_size: int = 64,
    max_targets: int | None = None,
    test_noise: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run all 6 UAV classifiers on the validation set.

    Returns
    -------
    softmaxes : (N_targets, L_uavs, n_classes)
    labels    : (N_targets,)
    """
    from ..train.train_resnet18 import _NumpyToTensorDataset

    val_sets = build_uav_datasets(
        root=data_root,
        train=False,
        per_uav_noise_levels=tuple([test_noise] * DEFAULT_NUM_UAVS),
        download=False,
    )
    L = len(models)
    n_total = len(val_sets[0])
    if max_targets is not None:
        n_total = min(n_total, max_targets)
    all_softmax = np.zeros((n_total, L, N_CLASSES), dtype=np.float32)
    labels = np.zeros(n_total, dtype=np.int64)

    for uav in range(L):
        loader = DataLoader(
            _NumpyToTensorDataset(val_sets[uav]),
            batch_size=batch_size, shuffle=False, num_workers=0,
        )
        out = []
        seen = 0
        for x, y in loader:
            x = x.to(device)
            logits = models[uav](x)
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
            yy = y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
            # Clip the last batch if it would overflow n_total.
            keep = min(yy.size, n_total - seen)
            if uav == 0:
                labels[seen:seen + keep] = yy[:keep]
            seen += keep
            if seen >= n_total:
                break
        out = np.concatenate(out, axis=0)[:n_total]
        all_softmax[:, uav, :] = out
    return all_softmax, labels


# ============================================================================ #
# Fusion runners (one trial = one (target, seed) combination)
# ============================================================================ #
def run_centralized(
    bpas: List[BPA],
    reliabilities: List[float],
    weights: List[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (probs, reliabilities used)."""
    out = centralized_maker(bpas, weights, reliabilities)
    return out.pignistic(), np.array(reliabilities)


def run_d_maker(
    bpas: List[BPA],
    reliabilities: List[float],
    weights: List[np.ndarray],
    graph,
    gamma: float = 0.5,
    eps: float = 1e-3,
    max_iters: int = 200,
) -> tuple[np.ndarray, np.ndarray, int]:
    proto = DMaker(gamma=gamma, epsilon=eps, max_iters=max_iters,
                   update_reliability=True)
    res = proto.run(
        bpas=bpas,
        reliabilities=reliabilities,
        weights=weights,
        graph_distance=graph.distance,
        adjacency=graph.adjacency,
    )
    # Each agent should converge to the same posterior; we average for safety.
    pigs = np.stack([b.pignistic() for b in res.final_bpa], axis=0)
    return pigs.mean(0), np.array(res.history_reliability[-1]), res.iterations


def run_dempster(
    bpas: List[BPA],
    graph,
) -> np.ndarray:
    out = dempster_consensus(bpas, adjacency=graph.adjacency)
    pigs = np.stack([b.pignistic() for b in out], axis=0)
    return pigs.mean(0)


def run_diging(
    bpas: List[BPA],
    graph,
    reliabilities: List[float],
    step_size: float = 0.05,
) -> np.ndarray:
    targets = np.stack([b.pignistic() for b in bpas], axis=0)
    out = diging(
        targets=targets,
        adjacency=graph.adjacency,
        step_size=step_size,
        weights=np.array(reliabilities, dtype=np.float64),
    )
    return out.mean(0)


def run_bayesian(
    bpas: List[BPA],
    graph,
    process_noise: float = 0.1,
) -> np.ndarray:
    out = bayesian_consensus(bpas, graph.adjacency, process_noise=process_noise)
    return np.stack(out, axis=0).mean(0)


def run_majority(bpas: List[BPA]) -> np.ndarray:
    votes = majority_vote(bpas)
    return votes / votes.sum()


# ============================================================================ #
# Experiment loop
# ============================================================================ #
@dataclass
class ExperimentConfig:
    n_seeds: int = 30
    max_targets_per_seed: int = 200
    gamma: float = 0.5
    epsilon: float = 1e-3
    max_iters: int = 200
    diging_step_size: float = 0.05
    bayes_process_noise: float = 0.1


def run_experiment(
    softmaxes: np.ndarray,
    labels: np.ndarray,
    cfg: ExperimentConfig,
    rng_seed_base: int = 0,
) -> Dict[str, TrialOutput]:
    """Run all fusion methods for cfg.n_seeds different jamming patterns.

    softmaxes : (N_targets, L, n_classes)
    labels    : (N_targets,)
    """
    N_total, L, n_classes = softmaxes.shape
    graph = hexagon_ring()
    jam_policy = default_uav_jamming()
    base_reliabilities = initial_reliabilities(DEFAULT_NOISE_LEVELS)
    weights = [variable_weights_uniform(n_classes) for _ in range(L)]
    methods = [
        "Centralized MAKER",
        "D-MAKER",
        "Dempster + Consensus",
        "Gradient tracking (DIGing)",
        "Bayesian filtering",
        "Majority voting",
    ]
    n_per_seed = min(cfg.max_targets_per_seed, N_total)

    # Per-method storage across all seed-target pairs.
    storage: Dict[str, dict] = {
        m: {"pred": [], "probs": [], "rel": [], "iters": [], "labels": []}
        for m in methods
    }

    for s in tqdm(range(cfg.n_seeds), desc="Seeds"):
        rng = np.random.default_rng(rng_seed_base + s)
        # For each seed, pick a different jammed-time pattern
        target_idx = rng.permutation(N_total)[:n_per_seed]
        sm = softmaxes[target_idx]            # (n_per_seed, L, C)
        lb = labels[target_idx]               # (n_per_seed,)

        # Apply jamming and reliability degradation per target
        rels = jam_policy.degrade_reliability(base_reliabilities)
        for t in range(n_per_seed):
            # Convert softmaxes -> BPAs
            bpas = [softmax_to_bpa(sm[t, i]) for i in range(L)]
            # Apply per-target packet drop
            bpas = jam_policy.transmit(bpas, rng)

            # ----- Centralized MAKER -----
            p, r = run_centralized(bpas, rels, weights)
            storage["Centralized MAKER"]["pred"].append(int(np.argmax(p)))
            storage["Centralized MAKER"]["probs"].append(p)
            storage["Centralized MAKER"]["rel"].append(r)
            storage["Centralized MAKER"]["iters"].append(1)
            storage["Centralized MAKER"]["labels"].append(int(lb[t]))

            # ----- D-MAKER -----
            p, r, it = run_d_maker(
                bpas, rels, weights, graph,
                gamma=cfg.gamma, eps=cfg.epsilon, max_iters=cfg.max_iters,
            )
            storage["D-MAKER"]["pred"].append(int(np.argmax(p)))
            storage["D-MAKER"]["probs"].append(p)
            storage["D-MAKER"]["rel"].append(r)
            storage["D-MAKER"]["iters"].append(it)
            storage["D-MAKER"]["labels"].append(int(lb[t]))

            # ----- Dempster + Consensus -----
            p = run_dempster(bpas, graph)
            storage["Dempster + Consensus"]["pred"].append(int(np.argmax(p)))
            storage["Dempster + Consensus"]["probs"].append(p)
            storage["Dempster + Consensus"]["rel"].append(np.full(L, np.nan))
            storage["Dempster + Consensus"]["iters"].append(0)
            storage["Dempster + Consensus"]["labels"].append(int(lb[t]))

            # ----- DIGing -----
            p = run_diging(bpas, graph, rels, step_size=cfg.diging_step_size)
            storage["Gradient tracking (DIGing)"]["pred"].append(int(np.argmax(p)))
            storage["Gradient tracking (DIGing)"]["probs"].append(p)
            storage["Gradient tracking (DIGing)"]["rel"].append(np.full(L, np.nan))
            storage["Gradient tracking (DIGing)"]["iters"].append(0)
            storage["Gradient tracking (DIGing)"]["labels"].append(int(lb[t]))

            # ----- Bayesian filter -----
            p = run_bayesian(bpas, graph, process_noise=cfg.bayes_process_noise)
            storage["Bayesian filtering"]["pred"].append(int(np.argmax(p)))
            storage["Bayesian filtering"]["probs"].append(p)
            storage["Bayesian filtering"]["rel"].append(np.full(L, np.nan))
            storage["Bayesian filtering"]["iters"].append(0)
            storage["Bayesian filtering"]["labels"].append(int(lb[t]))

            # ----- Majority voting -----
            p = run_majority(bpas)
            storage["Majority voting"]["pred"].append(int(np.argmax(p)))
            storage["Majority voting"]["probs"].append(p)
            storage["Majority voting"]["rel"].append(np.full(L, np.nan))
            storage["Majority voting"]["iters"].append(0)
            storage["Majority voting"]["labels"].append(int(lb[t]))

    out: Dict[str, TrialOutput] = {}
    for m in methods:
        out[m] = TrialOutput(
            method=m,
            pred=np.array(storage[m]["pred"], dtype=np.int64),
            probs=np.stack(storage[m]["probs"], axis=0).astype(np.float64),
            final_reliabilities=np.stack(storage[m]["rel"], axis=0).astype(np.float64),
            iterations=storage[m]["iters"],
        )
    # All methods share the same labels, but record explicitly:
    out["__labels__"] = TrialOutput(
        method="labels",
        pred=np.array(storage[methods[0]]["labels"], dtype=np.int64),
        probs=np.zeros((1, 1)),
        final_reliabilities=np.zeros((1, 1)),
    )
    return out


# ============================================================================ #
# Reporting
# ============================================================================ #
def summarize(results: Dict[str, TrialOutput], n_classes: int,
              corrupted_agents: Sequence[int],
              seed_size: int | None = None) -> pd.DataFrame:
    """Aggregate per-method metrics across all trials.

    If ``seed_size`` is provided, additionally compute the per-seed standard
    deviation by splitting the trials into ``n_total // seed_size`` groups
    and computing the metric within each group.  This produces the
    "mean +/- std over 30 independent runs" reporting style used in the
    paper.
    """
    labels = results["__labels__"].pred
    n_total = len(labels)
    rows = []
    for method, r in results.items():
        if method == "__labels__":
            continue
        acc = accuracy(labels, r.pred)
        f1 = macro_f1(labels, r.pred, n_classes=n_classes)
        brier = brier_score(labels, r.probs)
        ll = log_likelihood(labels, r.probs)

        if np.isnan(r.final_reliabilities).all():
            wr_sep = float("nan")
            traceab = float("nan")
        else:
            ground = np.tile(initial_reliabilities(DEFAULT_NOISE_LEVELS),
                             (r.final_reliabilities.shape[0], 1))
            wr_sep = weight_reliability_separation(r.final_reliabilities, ground)
            traceab = conflict_traceability(r.final_reliabilities, corrupted_agents)

        # Per-seed std
        per_seed_acc, per_seed_f1, per_seed_brier = [], [], []
        per_seed_wr, per_seed_tr = [], []
        if seed_size is not None and seed_size > 0:
            n_seeds = n_total // seed_size
            for s in range(n_seeds):
                slc = slice(s * seed_size, (s + 1) * seed_size)
                per_seed_acc.append(accuracy(labels[slc], r.pred[slc]))
                per_seed_f1.append(macro_f1(labels[slc], r.pred[slc], n_classes=n_classes))
                per_seed_brier.append(brier_score(labels[slc], r.probs[slc]))
                if not np.isnan(r.final_reliabilities).all():
                    per_seed_wr.append(weight_reliability_separation(
                        r.final_reliabilities[slc], ground[slc]))
                    per_seed_tr.append(conflict_traceability(
                        r.final_reliabilities[slc], corrupted_agents))

        rows.append({
            "method": method,
            "accuracy": acc,
            "accuracy_std": float(np.std(per_seed_acc)) if per_seed_acc else 0.0,
            "f1": f1,
            "f1_std": float(np.std(per_seed_f1)) if per_seed_f1 else 0.0,
            "brier": brier,
            "brier_std": float(np.std(per_seed_brier)) if per_seed_brier else 0.0,
            "log_likelihood": ll,
            "wr_separation": wr_sep,
            "wr_separation_std": float(np.std(per_seed_wr)) if per_seed_wr else float("nan"),
            "traceability": traceab,
            "traceability_std": float(np.std(per_seed_tr)) if per_seed_tr else float("nan"),
            "mean_iters": float(np.mean(r.iterations)) if r.iterations else 0.0,
        })
    return pd.DataFrame(rows)


def wilcoxon_pairwise(results: Dict[str, TrialOutput], labels: np.ndarray,
                      reference: str = "D-MAKER") -> pd.DataFrame:
    """Per-target signed-rank test of D-MAKER's correctness vs each baseline.

    For every target we compute a binary correctness indicator (1 if predicted
    label == truth else 0) for each method.  We then run a one-sided Wilcoxon
    signed-rank test of H0: D-MAKER == baseline against H1: D-MAKER > baseline
    at alpha = 0.05.
    """
    rows = []
    if reference not in results:
        return pd.DataFrame(rows)
    ref_correct = (results[reference].pred == labels).astype(np.float64)
    for m, r in results.items():
        if m in (reference, "__labels__"):
            continue
        other_correct = (r.pred == labels).astype(np.float64)
        p, sig = wilcoxon_compare(ref_correct, other_correct, alpha=0.05)
        rows.append({"reference": reference, "compared_against": m,
                     "p_value": p, "significant_at_0.05": sig})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", default="checkpoints")
    p.add_argument("--data-root", default="data/cifar")
    p.add_argument("--output", default="results/uav_swarm.csv")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--max-targets", type=int, default=200)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--epsilon", type=float, default=1e-3)
    p.add_argument("--max-iters", type=int, default=200)
    p.add_argument("--test-noise", type=float, default=0.10,
                   help="Per-UAV image noise applied at evaluation time. "
                        "Default 0.10 calibrates per-UAV accuracy to the "
                        "0.55-0.85 range reported in the paper.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = ExperimentConfig(
        n_seeds=args.seeds,
        max_targets_per_seed=args.max_targets,
        gamma=args.gamma,
        epsilon=args.epsilon,
        max_iters=args.max_iters,
    )
    device = torch.device(args.device)

    print(f"Loading 6 ResNet-18 checkpoints from {args.checkpoints} ...")
    models = load_classifiers(Path(args.checkpoints), device=device)

    print("Collecting softmax outputs on the validation set ...")
    sm, lb = collect_softmaxes(
        models, Path(args.data_root), device,
        max_targets=args.max_targets * 2,
        test_noise=args.test_noise,
    )
    print(f"  Got {sm.shape[0]} test targets across {sm.shape[1]} UAVs.")
    per_uav_acc = []
    for i in range(sm.shape[1]):
        preds = np.argmax(sm[:, i, :], axis=-1)
        per_uav_acc.append(float((preds == lb).mean()))
    print(f"  Per-UAV test accuracy: {[f'{a:.3f}' for a in per_uav_acc]}")

    print(f"Running experiment ({cfg.n_seeds} seeds, "
          f"{min(cfg.max_targets_per_seed, sm.shape[0])} targets/seed)...")
    results = run_experiment(sm, lb, cfg)

    df = summarize(
        results,
        n_classes=N_CLASSES,
        corrupted_agents=default_uav_jamming().jammed_agents,
        seed_size=args.max_targets,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    # Wilcoxon: is D-MAKER significantly more accurate than each baseline?
    sig_df = wilcoxon_pairwise(results, results["__labels__"].pred, reference="D-MAKER")
    sig_path = out_path.with_name(out_path.stem + "_wilcoxon.csv")
    sig_df.to_csv(sig_path, index=False)

    print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nWilcoxon (D-MAKER vs each baseline, one-sided 'greater'):")
    print(sig_df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nResults written to {out_path}")
    print(f"Significance written to {sig_path}")


if __name__ == "__main__":
    main()
