#!/usr/bin/env python3
"""Cross-platform one-click runner for the D-MAKER paper experiments.

Equivalent to ``run_all.cmd`` but works on Linux/macOS/Windows.

Sections covered:
    5.1.1  Datasets             (synthetic, UCI gas, simulated UAV swarm)
    5.2    Preliminary studies  (Figure 1)
    5.3    Ablation             (Table 3)
    5.4    Comparative          (Table 4, Figure 5)
    5.5    Extended studies     (Figures 4, 6, 7 + Table 2 + dynamic+async)

Usage:
    python run_all.py                                       # full pipeline
    python run_all.py --skip-train                          # use synthetic softmax (faster)
    python run_all.py --skip-uci                            # if no internet for UCI download
    python run_all.py --skip-geom                           # skip Stage B Lite (3D geometric)
    python run_all.py --skip-train --skip-uci --skip-geom   # algorithm-only, < 5 min

Outputs are written to ``results/``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(*args: str) -> None:
    """Run a Python module as ``python -m <module> ...`` and abort on failure."""
    cmd = [sys.executable, "-m", *args]
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        sys.exit(f"Step failed: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip ResNet-18 training (uses synthetic softmax instead).")
    parser.add_argument("--skip-uci", action="store_true",
                        help="Skip the UCI Gas Sensor dataset (no internet required).")
    parser.add_argument("--skip-uav-real", action="store_true",
                        help="Skip the real-ResNet-18 UAV experiment.")
    parser.add_argument("--skip-geom", action="store_true",
                        help="Skip the Stage B Lite 3D-geometric renderer experiment.")
    args = parser.parse_args()

    Path("results").mkdir(exist_ok=True)

    print("=" * 60)
    print("D-MAKER Experimental Framework")
    print("=" * 60)

    print("\n=== [1/10] Sanity tests ===")
    _run("pytest", "dmaker_light/tests/test_core.py", "-v", "--tb=short")

    print("\n=== [2/10] Synthetic 8-agent dataset (Table 4 row 1) ===")
    _run("dmaker_light.experiments.run_synthetic", "--output", "results/synthetic.csv")

    if args.skip_uci:
        print("\n=== [3/10] UCI gas sensor SKIPPED ===")
    else:
        print("\n=== [3/10] UCI gas sensor dataset (Table 4 row 2; downloads ~70 MB) ===")
        _run("dmaker_light.experiments.run_uci_gas", "--max-eval", "1500",
             "--output", "results/uci_gas.csv")

    print("\n=== [4/10] UAV swarm with synthetic softmaxes (Table 4 row 3, fast) ===")
    _run("dmaker_light.experiments.dry_run", "--seeds", "30", "--targets", "200",
         "--difficulty", "7.0", "--output", "results/uav_swarm.csv")

    if args.skip_train:
        print("\n=== [5/10] Skip ResNet-18 training (--skip-train) ===")
    else:
        print("\n=== [5/10] Train 6 ResNet-18 classifiers (10 epochs each, ~30 min on GPU) ===")
        _run("dmaker_light.train.train_resnet18",
             "--epochs", "10", "--batch-size", "256", "--output", "checkpoints")

    if args.skip_uav_real:
        print("\n=== [6/10] Skip real-ResNet-18 UAV experiment ===")
    else:
        print("\n=== [6/10] UAV swarm with real ResNet-18 inference (Table 4 row 3, paper-grade) ===")
        _run("dmaker_light.experiments.run_uav_swarm",
             "--checkpoints", "checkpoints", "--data-root", "data/cifar",
             "--max-targets", "200", "--seeds", "30", "--test-noise", "0.04",
             "--output", "results/uav_swarm_real.csv")

    if args.skip_geom:
        print("\n=== [6b/10] Skip Stage B Lite geometric renderer experiment ===")
    else:
        print("\n=== [6b/10] UAV swarm with 3D geometric renders (Stage B Lite) ===")
        _run("dmaker_light.experiments.run_uav_swarm_geometric",
             "--epochs", "8", "--train-targets", "1200", "--eval-targets", "600",
             "--seeds", "30", "--max-targets", "200", "--batch-size", "128",
             "--test-noise", "0.06", "--output", "results/uav_swarm_geometric.csv")
        _run("dmaker_light.airsim_integration.geometric_renderer",
             "--out", "results/geometric_views_demo.png",
             "--n-targets", "4", "--image-size", "96")

    print("\n=== [7/10] Ablation study (Table 3) ===")
    _run("dmaker_light.experiments.run_ablation",
         "--seeds", "10", "--targets", "100",
         "--output", "results/ablation.csv")

    print("\n=== [8/10] Render full Table 4 (LaTeX) + scatter figure ===")
    _run("dmaker_light.experiments.compose_table4")
    uav_real = Path("results/uav_swarm_real.csv")
    scatter_input = uav_real if uav_real.exists() else Path("results/uav_swarm.csv")
    _run("dmaker_light.experiments.plot_results",
         "--input", str(scatter_input), "--out-dir", "results")

    print("\n=== [9/10] Convergence + topology + sensitivity + mis-spec figures ===")
    _run("dmaker_light.experiments.plot_convergence", "--out-dir", "results")
    _run("dmaker_light.experiments.plot_convergence_rate", "--out-dir", "results")
    _run("dmaker_light.experiments.plot_sensitivity",
         "--seeds", "5", "--targets", "100", "--out-dir", "results")
    _run("dmaker_light.experiments.plot_misspec", "--out-dir", "results")

    print("\n=== [10/10] Communication scalability + dynamic/async robustness ===")
    _run("dmaker_light.experiments.run_scalability",
         "--output", "results/scalability.csv")
    _run("dmaker_light.experiments.run_dynamic", "--max-iters", "80", "--out-dir", "results")

    print("\n=== DONE ===")
    print("All results written under results/")


if __name__ == "__main__":
    main()
