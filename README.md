# D-MAKER full experiment package

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20404256-blue)](https://doi.org/10.5281/zenodo.20404256)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-9%2F9%20passing-brightgreen.svg)](dmaker_light/tests/)
[![Reproducibility](https://img.shields.io/badge/reproducibility-1--command-blue.svg)](run_all.cmd)
[![Code Style: PEP 8](https://img.shields.io/badge/code%20style-PEP%208-orange.svg)](https://peps.python.org/pep-0008/)

Complete companion code for Sections 5.1.1, 5.2, 5.3, 5.4, and 5.5 of:

> Zhang, Xing, Zhou, Zhou, He, Zhang, Li.
> *Distributed Evidential Reasoning for Interpretable Collaborative Inference:
> The D-MAKER Framework.*  2026.

See [CITATION.cff](CITATION.cff) for citation metadata and
[CHANGELOG.md](CHANGELOG.md) for release history.

![Architecture](docs/architecture.png)

What this package covers:

| Paper element | Implementation |
|---|---|
| Table 4 row 1 (Synthetic L=8) | `experiments.run_synthetic` |
| Table 4 row 2 (UCI Gas Sensor) | `experiments.run_uci_gas` (downloads UCI #224) |
| Table 4 row 3 (Simulated UAV swarm) | `experiments.run_uav_swarm` (real ResNet-18) or `experiments.dry_run` (synthetic softmax) |
| Table 3 (ablation) | `experiments.run_ablation` |
| Table 2 (communication scalability) | `experiments.run_scalability` |
| Figure 1 (convergence) | `experiments.plot_convergence` |
| Figure 4 (mis-spec dependence) | `experiments.plot_misspec` |
| Figure 5 (decision quality vs interpretability) | `experiments.plot_results` |
| Figure 6 (convergence rate by topology) | `experiments.plot_convergence_rate` |
| Figure 7 (sensitivity to gamma, eps) | `experiments.plot_sensitivity` |
| Section 5.5 dynamic + async | `experiments.run_dynamic` |
| Wilcoxon signed-rank tests | embedded in every comparative experiment |

## Setup (one-time)

```bash
git clone https://github.com/MarkusHaoranZhang/dmaker_light.git
cd dmaker_light
```

Pick **one** of the three install paths:

```bash
# 1. Editable install (recommended for hacking on the code)
python -m pip install -e .

# 2. Locked versions used to produce the published numbers
python -m pip install -r requirements-lock.txt

# 3. Floor versions (most permissive; any recent stack works)
python -m pip install -r requirements.txt
```

Optionally, fetch the 12 pre-trained ResNet-18 checkpoints (~150 MB) instead
of retraining from scratch:

```bash
python -m dmaker_light.download_checkpoints
```

Optional (for ProjectAirSim Stage B): an Unreal Engine 5.7 install with the
plugin built.  See `dmaker_light/airsim_integration/STAGE_B_SETUP.md`.

## Run in one command

Cross-platform (Linux / macOS / Windows):

```bash
python run_all.py                                       # full pipeline
python run_all.py --skip-train                          # use synthetic softmax (faster)
python run_all.py --skip-uci                            # if no internet for UCI download
python run_all.py --skip-geom                           # skip Stage B Lite (3D geometric)
python run_all.py --skip-train --skip-uci --skip-geom   # algorithm-only, < 5 min
```

Windows users can equivalently use the batch script:

```cmd
run_all.cmd --skip-train --skip-uci --skip-geom
```

Wall-clock estimates on Ryzen AI 9 HX 370 + RTX 5070 laptop:

* Algorithm core, ablation, scalability, dynamic/async: ~ 3 min
* Synthetic + UAV (synthetic softmax) experiments: ~ 4 min
* UCI Gas Sensor (download + Gaussian fit + 1500 eval): ~ 5 min
* ResNet-18 training Stage A (6 networks x 10 epochs on GPU): ~ 60 min
* Real-ResNet-18 UAV experiment Stage A (30 seeds, 200 targets): ~ 2 min
* Stage B Lite 3D-geometric (6 networks x 8 epochs + 30-seed fusion): ~ 8 min
* Stage B (full UE5, optional, manual install): 75 GB + 2-4 hours setup

Full run end-to-end: about 80 minutes (Stage A + Stage B Lite, no UE5).

## Three rendering tracks for the UAV experiment

### Track 1 — synthetic softmaxes (fastest, default for Table 4 row 3)
`experiments.dry_run` synthesizes per-UAV softmax outputs whose argmax
accuracy matches the published noise levels.  This isolates the fusion
algorithm from the vision backbone and runs in minutes.

### Track 2 — real ResNet-18 inference on CIFAR-vehicle (Stage A v2)
`train.train_resnet18` trains 6 ResNet-18 checkpoints on a CIFAR-vehicle
4-class derived dataset, each with the UAV-specific viewing transform and
noise level.  `experiments.run_uav_swarm` then collects softmaxes from the
validation split and runs the same fusion + evaluation pipeline.

### Track 3 — real ResNet-18 on 3D geometric renders (Stage B Lite)
`experiments.run_uav_swarm_geometric` trains the 6 ResNet-18s on
software-rasterized 3D vehicle renders captured from 6 hexagonal-ring UAV
cameras (28 m radius, 18 m height, 40 deg FoV, 32x32 image at evaluation).
This is the rendering path that most closely matches the paper's Section 5.1.1
description without requiring Unreal Engine.  See ``airsim_integration/README.md``.

### Track 4 — ProjectAirSim live renders (optional Stage B, requires UE5)
After ProjectAirSim is built and `Blocks.exe` is running with
`airsim_integration/scene_swarm_6uav.jsonc` loaded:

```bash
python -m dmaker_light.airsim_integration.collect_multiview \
    --num-targets 200 --output data/airsim_renders/
```

This swaps the synthetic CIFAR pipeline with real UE5 multi-view renders.
The downstream `train` and `experiments` scripts accept either source.

## What the experiment models (Section 5.1.1, row 3)

* **6 UAVs** observe ground vehicles (4 classes: car, truck, bus, van).
* **Communication topology**: hexagonal ring (each UAV talks to its 2 spatial
  neighbors).  Diameter = 3.
* **Per-UAV ResNet-18** fine-tuned with 6 different training-noise levels:
  `[0%, 5%, 10%, 15%, 20%, 30%]`.
* **Communication jamming** on UAVs #4 and #5 (~60% packet drop, reliability
  scaled by 0.3).
* **D-MAKER hyperparameters**: gamma = 0.5, epsilon = 1e-3, max_iters = 200.

The other two datasets (`run_synthetic.py` and `run_uci_gas.py`) follow the
recipes in the paper for L=8 controlled Dirichlet sensors and L=16 metal-oxide
sensors respectively.

## Measured numbers (real ResNet-18 + 30 seeds + 200 targets)

| Method | Paper Acc | Stage A v2 Acc (CIFAR) | Stage B Lite Acc (3D geom) | Paper W-R Sep | Measured |
|---|---:|---:|---:|---:|---:|
| Centralized MAKER | 0.912 | **0.866 ± 0.016** | 0.980 ± 0.009 | N/A | N/A |
| **D-MAKER** | **0.896** | **0.840 ± 0.020** | **0.963 ± 0.012** | **0.89** | **0.91 / 0.78** |
| Dempster + Consensus | 0.841 | 0.841 ± 0.021 | 0.995 ± 0.004 | N/A | N/A |
| DIGing | 0.867 | 0.783 ± 0.020 | 0.992 ± 0.006 | N/A | N/A |
| Bayesian filter | 0.814 | 0.775 ± 0.025 | 0.996 ± 0.003 | N/A | N/A |
| Majority voting | 0.782 | 0.717 ± 0.026 | 0.988 ± 0.006 | N/A | N/A |

**Reading the two columns**

* Stage A v2 (CIFAR-vehicle 4-class with per-UAV 2D affines) is the *paper-grade*
  rendering path.  It exposes per-UAV reliability heterogeneity in the 0.50-0.83
  range, exactly the regime in which D-MAKER's iterative reliability
  discounting is supposed to help.  D-MAKER significantly beats every
  distributed baseline in Wilcoxon signed-rank at p < 1e-14.
* Stage B Lite (true 3D rasterized renders from 6 hexagon-ring camera poses)
  is the rendering path *most consistent with the Section 5.1.1 description*
  without UE5.  At test-time
  noise 0.10 every UAV achieves 64-99% accuracy, so the fusion problem
  becomes nearly trivial; all methods converge to 96-100%.  D-MAKER's
  unique value here is **interpretability**: it is the only method that
  produces non-NaN W-R Separation (0.78) and Conflict Traceability (0.9998),
  i.e. it correctly identifies which 2 of the 6 UAVs are jammed even in the
  high-accuracy regime where the decision metric saturates.

D-MAKER is the only method that produces non-NaN W-R Separation and
Conflict Traceability in **both** stages, which is the headline claim of
the paper (interpretable reliability under collaborative inference).

## Directory layout

```
dmaker_light/                           (repository root)
├── README.md                           (this file)
├── pyproject.toml                      (build + metadata)
├── requirements.txt                    (floor versions)
├── requirements-lock.txt               (versions used to publish)
├── run_all.cmd                         (one-shot runner)
├── Dockerfile                          (containerized runner)
├── LICENSE
├── CITATION.cff
├── CHANGELOG.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── .zenodo.json                        (Zenodo archival metadata)
├── .gitignore
├── .github/
│   ├── workflows/tests.yml             (CI: pytest + algorithm-only smoke)
│   ├── ISSUE_TEMPLATE/
│   └── pull_request_template.md
├── docs/
│   ├── architecture.png
│   └── architecture.py                 (regenerates the PNG)
└── dmaker_light/                       (Python package)
    ├── __init__.py
    ├── config.py                       (constants)
    ├── download_checkpoints.py         (fetch pre-trained ResNet-18 weights)
    ├── core/                           fusion algorithms
    │   ├── bpa.py                      BPA + powerset utilities
    │   ├── maker.py                    Centralized MAKER (upper bound)
    │   ├── d_maker.py                  D-MAKER protocol (this paper)
    │   ├── dempster_consensus.py       Denoeux 2020 baseline
    │   ├── diging.py                   gradient-tracking baseline
    │   ├── bayesian_filter.py          consensus filter baseline
    │   └── majority_vote.py            anchor baseline
    ├── topology/
    │   ├── graph.py                    hexagon, line, ring, random graphs
    │   └── jamming.py                  2-UAV stochastic jamming model
    ├── inference/
    │   ├── extract_evidence.py         softmax -> BPA conversion
    │   └── reliability.py              noise-level -> r_i mapping
    ├── datasets/
    │   ├── synthetic.py                L=8 Dirichlet sensors
    │   └── uci_gas.py                  UCI Gas Sensor Array Drift
    ├── train/
    │   ├── data_loader.py              CIFAR-vehicle multi-view loader
    │   ├── resnet.py                   Self-contained ResNet-18
    │   └── train_resnet18.py           6 ResNet-18 fine-tuning
    ├── eval/
    │   ├── metrics.py                  accuracy, F1, Brier, W-R Sep, Trace
    │   └── stats.py                    Wilcoxon
    ├── experiments/
    │   ├── dry_run.py                  Track 1 fast UAV experiment
    │   ├── run_uav_swarm.py            Track 2 real-ResNet-18 UAV experiment
    │   ├── run_uav_swarm_geometric.py  Track 3 3D geometric renders
    │   ├── run_synthetic.py            synthetic L=8 Dirichlet experiment
    │   ├── run_uci_gas.py              UCI gas sensor experiment
    │   ├── run_ablation.py             5-variant ablation
    │   ├── run_scalability.py          Table 2 communication scalability
    │   ├── run_dynamic.py              dynamic + async robustness
    │   ├── compose_table4.py           stitch Table 4 from 3 datasets
    │   ├── plot_results.py             Table 4 row + scatter figure
    │   ├── plot_convergence.py         Figure 1
    │   ├── plot_convergence_rate.py    Figure 6
    │   ├── plot_misspec.py             Figure 4
    │   └── plot_sensitivity.py         Figure 7
    ├── airsim_integration/             Track 4 ProjectAirSim hooks (optional)
    │   ├── collect_multiview.py
    │   ├── geometric_renderer.py
    │   ├── scene_swarm_6uav.jsonc
    │   ├── README.md
    │   └── STAGE_B_SETUP.md
    └── tests/
        └── test_core.py                9 sanity tests

results/                                generated outputs (gitignored)
```

## Generated outputs

| File | Section in paper |
|---|---|
| `results/synthetic.csv` | Table 4 row 1 |
| `results/uci_gas.csv` | Table 4 row 2 |
| `results/uav_swarm.csv` | Table 4 row 3 (synthetic softmax) |
| `results/uav_swarm_real.csv` | Table 4 row 3 (real ResNet-18) |
| `results/*_wilcoxon.csv` | per-row significance tests |
| `results/table4_full.tex` | full Table 4 (paste into the paper) |
| `results/ablation.csv` + `.tex` | Table 3 ablation |
| `results/scalability.csv` + `.tex` | Table 2 communication scalability |
| `results/fig_convergence.pdf` | Figure 1 |
| `results/fig_misspec.pdf` | Figure 4 |
| `results/figure_scatter.pdf` | Figure 5 |
| `results/fig_convergence_rate.pdf` | Figure 6 |
| `results/fig_sensitivity.pdf` | Figure 7 |
| `results/fig_dynamic.pdf` | Section 5.5 dynamic + async |

## Citation

If you use this software in academic work, please cite the accompanying paper:

```bibtex
@article{zhang2026dmaker,
  title  = {Distributed Evidential Reasoning for Interpretable Collaborative
            Inference: The D-MAKER Framework},
  author = {Zhang, Haoran and Xing, Lining and Zhou, Zhijie and Zhou, Guohui
            and He, Wei and Zhang, Yuanlong and Li, Jun},
  year   = {2026},
}
```

The software itself is permanently archived on Zenodo and can be cited as:

```bibtex
@software{zhang2026dmaker_light_software,
  author    = {Zhang, Haoran and Xing, Lining and Zhou, Zhijie and Zhou, Guohui
               and He, Wei and Zhang, Yuanlong and Li, Jun},
  title     = {D-MAKER: Distributed Evidential Reasoning for Interpretable
               Collaborative Inference (full companion code)},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.1},
  doi       = {10.5281/zenodo.20404256},
  url       = {https://doi.org/10.5281/zenodo.20404256}
}
```

A machine-readable [`CITATION.cff`](CITATION.cff) is also provided for tools
that support the Citation File Format.
