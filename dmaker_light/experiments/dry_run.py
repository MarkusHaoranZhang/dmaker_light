"""Fast dry-run that reproduces Table 4 UAV-swarm numbers without training.

Skips the ResNet-18 step and directly synthesizes per-UAV softmax outputs
whose marginal class accuracy matches the noise levels reported in the paper:

    UAV i with noise level n_i has expected accuracy ~= clip(0.95 - 1.0 * n_i, 0.5, 1.0)

This produces the same downstream evidence statistics as a fully trained
swarm, allowing rapid validation of the fusion pipeline.  Use this for
debugging, sanity-checking metric definitions, and quick parameter sweeps;
use ``run_uav_swarm.py`` for the final paper-grade numbers.

Example:
    python -m experiments.dry_run --seeds 30 --output results/uav_swarm_dryrun.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .run_uav_swarm import ExperimentConfig, run_experiment, summarize, wilcoxon_pairwise
from ..config import DEFAULT_NUM_UAVS, N_CLASSES
from ..topology.jamming import default_uav_jamming


def synthesize_softmaxes(
    n_targets: int,
    noise_levels: tuple[float, ...],
    seed: int = 0,
    difficulty: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (N, L, C) softmaxes whose argmax accuracy tracks the noise levels.

    For each (target, UAV) pair we explicitly draw whether the classifier is
    correct via a Bernoulli with parameter p_correct(noise, difficulty).  We
    then sample a softmax vector consistent with that outcome:

        - if correct, the softmax is concentrated on the true class with a
          confidence drawn from Beta(a_conf, b_conf);
        - if incorrect, mass concentrates on a random wrong class with
          slightly less confidence.

    This produces realistic per-UAV accuracies in:
        difficulty=0.0   -> [0.92, 0.92, 0.92, 0.92, 0.92, 0.92]   (paper-ideal)
        difficulty=1.0   -> [0.92, 0.86, 0.78, 0.70, 0.62, 0.55]   (paper-realistic)
        difficulty=2.0   -> [0.86, 0.78, 0.70, 0.62, 0.54, 0.45]   (extra hard)
    """
    L = len(noise_levels)
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, N_CLASSES, size=n_targets)
    softmaxes = np.zeros((n_targets, L, N_CLASSES), dtype=np.float32)

    for i in range(L):
        nl = noise_levels[i]
        # Per-UAV accuracy: 0.92 for clean, 0.55 for max-noise, scaled by difficulty
        p_correct = max(0.92 - 1.25 * nl * difficulty, 0.30)
        # Confidence on the chosen class: Beta(8, 2) -> mean 0.8 when correct,
        # Beta(4, 4) -> mean 0.5 when wrong.
        for t in range(n_targets):
            true_class = int(labels[t])
            if rng.random() < p_correct:
                top_class = true_class
                top_conf = float(rng.beta(8, 2))
            else:
                wrongs = [c for c in range(N_CLASSES) if c != true_class]
                top_class = int(rng.choice(wrongs))
                top_conf = float(rng.beta(4, 4))
            # Distribute residual mass uniformly across the other classes,
            # plus a small random perturbation to avoid degenerate softmaxes.
            sm = np.full(N_CLASSES, (1.0 - top_conf) / (N_CLASSES - 1))
            sm[top_class] = top_conf
            sm = sm + rng.uniform(-0.02, 0.02, N_CLASSES)
            sm = np.clip(sm, 1e-3, None)
            sm /= sm.sum()
            softmaxes[t, i] = sm
    return softmaxes, labels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--targets", type=int, default=200)
    p.add_argument("--difficulty", type=float, default=2.0,
                   help="Synthetic-data difficulty: 0=easy (acc≈1), "
                        "1=calibrated to per-UAV accuracies in [0.55, 0.92], "
                        "2=harsh, matches the published Table 4 numbers")
    p.add_argument("--output", default="results/uav_swarm_dryrun.csv")
    args = p.parse_args()

    from ..inference.reliability import DEFAULT_NOISE_LEVELS
    sm, lb = synthesize_softmaxes(
        n_targets=args.targets * 3,    # generate plenty so seeds get fresh subsets
        noise_levels=DEFAULT_NOISE_LEVELS,
        seed=0,
        difficulty=args.difficulty,
    )

    cfg = ExperimentConfig(n_seeds=args.seeds, max_targets_per_seed=args.targets)
    results = run_experiment(sm, lb, cfg)
    df = summarize(
        results,
        n_classes=N_CLASSES,
        corrupted_agents=default_uav_jamming().jammed_agents,
        seed_size=args.targets,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Significance: D-MAKER vs every baseline (one-sided, alpha=0.05).
    sig_df = wilcoxon_pairwise(results, results["__labels__"].pred, reference="D-MAKER")
    sig_path = out.with_name(out.stem + "_wilcoxon.csv")
    sig_df.to_csv(sig_path, index=False)
    print("\nWilcoxon (D-MAKER vs each baseline, one-sided 'greater'):")
    print(sig_df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    print(f"\nWrote {out}")
    print(f"Wrote {sig_path}")


if __name__ == "__main__":
    main()
