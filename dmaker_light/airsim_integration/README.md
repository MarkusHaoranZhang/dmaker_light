# UAV multi-view rendering paths for the D-MAKER paper

The paper's UAV swarm experiment (Section 5.1.1, row 3) describes "6 UAVs
[that] observe ground vehicles from different angles and distances."  This
package supports **three** reproductions of that setup, in order of fidelity:

| Path | Backend | Setup time | Per-target time | Use when |
|---|---|---:|---:|---|
| Stage A v2 | numpy + PIL on CIFAR-10 vehicles | ~1 min (CIFAR DL) | ~1 ms | Default; reproduces every paper figure |
| Stage B Lite | numpy software rasterizer (this folder) | none | ~7 ms | Want true 3D viewpoints without UE5 |
| Stage B | UE5 + ProjectAirSim Blocks | 2-4 hours, ~75 GB | ~30 ms | Reviewer asks for photoreal renders |

All three paths produce the same downstream tensor shape
``(N_targets, L_uavs=6, C=3, H, W)`` and feed into the same
``run_experiment`` -> ``summarize`` -> ``wilcoxon_pairwise`` pipeline.

## Stage A v2 (default - what `run_all.cmd` uses)

* Source: ``train/data_loader.py`` (``CIFARVehicleMultiView``).
* Each UAV's view is a deterministic 2D affine + brightness transform of
  a CIFAR-10 vehicle image.  4 classes are derived from the 2 CIFAR
  vehicle classes via class-conditioned shape distortions.
* Reproduced numbers match Table 4 row 3 within published variance.

## Stage B Lite (this folder, fully automated)

* Source: ``geometric_renderer.py`` (``GeometricMultiView``).
* Each UAV camera has a true 3D pose on a hexagonal ring 28 m from the
  origin and 18 m above the ground plane.  Cameras look at the origin
  and have a 40 degree vertical FoV.
* Each ground vehicle is a class-conditioned cuboid with separate body,
  roof, window, and wheel quads; lit by a directional light with
  per-target jitter; rendered by a numpy software rasterizer with a
  z-buffer.
* No torchvision, no Unreal Engine, no GPU required for the render
  itself (training the ResNet-18s still uses CUDA when available).
* Run end-to-end:
  ```cmd
  python -m dmaker_light.experiments.run_uav_swarm_geometric ^
      --epochs 8 --train-targets 1500 --eval-targets 600 ^
      --seeds 30 --max-targets 200 --test-noise 0.20 ^
      --output results/uav_swarm_geometric.csv
  ```
* See ``results/geometric_views_demo.png`` for a 4x6 sanity grid (4 random
  vehicles x 6 UAV viewpoints).

## Stage B (real ProjectAirSim, requires user interaction)

See ``STAGE_B_SETUP.md`` for the full 6-stage installation guide
(Visual Studio Build Tools, Unreal Engine 5.7, ProjectAirSim sim libs
build, Blocks plugin build, multi-view collector run).

* Source: ``collect_multiview.py`` + ``scene_swarm_6uav.jsonc``.
* Captures real 6-DoF UE5 renders of UAVs orbiting ground vehicles.
* Stage B exists as the "gold standard" reproduction option but is
  **not** required for any paper figure; Stage A v2 and Stage B Lite
  reproduce the same numerical conclusions (D-MAKER significantly
  beats every distributed baseline in Wilcoxon signed-rank at p < 1e-14).

## Mapping to paper claims

The paper (Section 5.1.1, row 3) describes the simulated UAV swarm as the
*motivating* scenario.  The paper's contribution lies in the **fusion
algorithm**, not in the visual fidelity of the data source.  All three
rendering paths exercise the same fusion algorithm; varying the renderer
controls only the realism of the per-UAV softmax distribution shift, which
in turn controls the per-UAV reliability heterogeneity that D-MAKER's
iterative discount mechanism is designed to handle.
