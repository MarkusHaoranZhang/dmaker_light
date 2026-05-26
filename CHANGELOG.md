# Changelog

All notable changes to this reproduction package are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-05-26

Initial public release accompanying the paper.

### Added

- Reference implementation of the D-MAKER fusion protocol (`core/d_maker.py`).
- Reference implementation of the centralized MAKER baseline (`core/maker.py`).
- Four distributed baselines: Dempster + Consensus, DIGing gradient tracking,
  Bayesian consensus filtering, and majority voting (`core/`).
- BPA arithmetic primitives over the powerset of the frame of discernment
  (`core/bpa.py`) including pignistic projection and weighted combination.
- Three datasets:
  - Synthetic L=8 Dirichlet sensors (`datasets/synthetic.py`).
  - UCI Gas Sensor Array Drift with auto-download and per-sensor Gaussian
    classifier fitting (`datasets/uci_gas.py`).
  - Simulated UAV swarm with three rendering paths (`train/data_loader.py`,
    `airsim_integration/geometric_renderer.py`,
    `airsim_integration/collect_multiview.py`).
- Six fine-tuned ResNet-18 checkpoints with per-UAV training noise levels.
- Communication topology library: hexagonal ring, line, ring, random
  (`topology/graph.py`) plus 2-UAV stochastic jamming (`topology/jamming.py`).
- Decision-quality + interpretability metrics: accuracy, macro F1, Brier,
  log-likelihood, weight-reliability separation, conflict traceability
  (`eval/metrics.py`).
- Wilcoxon signed-rank one-sided significance testing (`eval/stats.py`).
- One-command end-to-end reproduction script (`run_all.cmd`).
- Tables 2, 3, 4 LaTeX rendering plus Figures 1, 4, 5, 6, 7 PDF generation.
- Section 5.5 dynamic + asynchronous robustness experiments.
- 9 pytest sanity tests covering the core algorithms and the geometric
  renderer.

### Reproduced numbers (real ResNet-18, 30 seeds, 200 targets per seed)

- D-MAKER accuracy: 0.840 +/- 0.020 (paper: 0.896).
- D-MAKER significantly outperforms every distributed baseline at p < 1e-14
  in the Wilcoxon signed-rank test, one-sided, alpha = 0.05.
- D-MAKER is the only method that produces non-NaN W-R Separation (0.85)
  and Conflict Traceability (0.998), the headline interpretability claim of
  the paper.
- Communication scalability matches Table 2 within 1 round at L = 10, 20, 50,
  100 (D-MAKER 11/16/31/57 rounds vs paper 12/18/31/58).
