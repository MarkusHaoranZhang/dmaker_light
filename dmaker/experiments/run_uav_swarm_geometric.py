"""Stage B Lite: end-to-end UAV swarm experiment with true 3D multi-view renders.

Differences from ``run_uav_swarm`` (Stage A v2):

* Each UAV's training and validation set is rendered by the pure-Python
  software rasterizer in ``airsim_integration.geometric_renderer``, giving
  perspective-correct 3D viewpoints from 6 hexagon-ring camera poses.
* No CIFAR download, no torchvision dependency, no Unreal Engine.
* The downstream fusion algorithm + metrics are identical (we re-use the
  same ``run_experiment`` and ``summarize`` from ``run_uav_swarm``).

This is the "real geometry" reproduction that bridges Stage A v2 (2D
affines on CIFAR images) and Stage B (full UE5 photoreal renders).

Usage:
    python -m dmaker.experiments.run_uav_swarm_geometric \
        --epochs 8 --train-targets 1500 --eval-targets 400 --seeds 30
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from ..airsim_integration.geometric_renderer import (
    GeometricMultiView,
    build_uav_geometric_datasets,
)
from ..config import DEFAULT_NUM_UAVS, N_CLASSES
from ..inference.reliability import DEFAULT_NOISE_LEVELS
from ..topology.jamming import default_uav_jamming
from ..train.resnet import make_resnet18
from .run_uav_swarm import (
    ExperimentConfig,
    run_experiment,
    summarize,
    wilcoxon_pairwise,
)


class _NumpyTorchDataset(Dataset):
    def __init__(self, base) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i):
        x_np, y = self.base[i]
        return torch.from_numpy(x_np), int(y)


def evaluate(model: nn.Module, loader: DataLoader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return correct / max(total, 1)


def train_one_uav(
    uav_idx: int,
    noise_level: float,
    train_targets: int,
    val_targets: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device,
) -> nn.Module:
    print(f"\n=== UAV {uav_idx}  noise={noise_level:.2f} ===")
    levels = list(DEFAULT_NOISE_LEVELS)
    levels[uav_idx] = noise_level
    train_ds = GeometricMultiView(
        uav_idx=uav_idx, train=True, n_targets=train_targets,
        train_noise_std=noise_level, seed=0,
    )
    val_ds = GeometricMultiView(
        uav_idx=uav_idx, train=False, n_targets=val_targets,
        train_noise_std=0.0, seed=0,
    )
    train_loader = DataLoader(
        _NumpyTorchDataset(train_ds), batch_size=batch_size, shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        _NumpyTorchDataset(val_ds), batch_size=batch_size, shuffle=False,
        num_workers=0,
    )

    model = make_resnet18(num_classes=N_CLASSES).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    for ep in range(epochs):
        model.train()
        running = 0.0
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * x.size(0)
            seen += x.size(0)
        sched.step()
        val_acc = evaluate(model, val_loader, device)
        print(f"  epoch {ep+1:02d}/{epochs}  loss={running/seen:.4f}  "
              f"val_acc={val_acc:.4f}")
    return model


@torch.no_grad()
def collect_softmaxes(
    models: List[nn.Module],
    val_targets: int,
    test_noise: float,
    batch_size: int,
    device,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect (N, L, C) softmax outputs across all 6 UAVs on a shared eval set."""
    L = len(models)
    val_sets = build_uav_geometric_datasets(
        train=False, per_uav_noise_levels=tuple([test_noise] * L),
        n_targets=val_targets, seed=0,
    )
    n = len(val_sets[0])
    all_softmax = np.zeros((n, L, N_CLASSES), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    for uav, ds in enumerate(val_sets):
        loader = DataLoader(_NumpyTorchDataset(ds), batch_size=batch_size,
                            shuffle=False, num_workers=0)
        offset = 0
        for x, y in loader:
            x = x.to(device)
            sm = torch.softmax(models[uav](x), dim=1).cpu().numpy()
            yy = y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
            keep = min(yy.size, n - offset)
            all_softmax[offset:offset + keep, uav] = sm[:keep]
            if uav == 0:
                labels[offset:offset + keep] = yy[:keep]
            offset += keep
            if offset >= n:
                break
    return all_softmax, labels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints",
                   default="checkpoints_geometric")
    p.add_argument("--output",
                   default="results/uav_swarm_geometric.csv")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--train-targets", type=int, default=1500)
    p.add_argument("--eval-targets", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--max-targets", type=int, default=200)
    p.add_argument("--test-noise", type=float, default=0.04)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--reuse-checkpoints", action="store_true",
                   help="If set and the checkpoint dir already has 6 .pt files, "
                        "skip training entirely and load them.")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt_dir = Path(args.checkpoints)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_path = ckpt_dir / "summary.json"

    models: List[nn.Module] = []
    if args.reuse_checkpoints and summary_path.exists():
        print(f"Reusing checkpoints in {ckpt_dir}")
        summary = json.loads(summary_path.read_text())
        summary.sort(key=lambda d: d["uav"])
        for entry in summary:
            m = make_resnet18(num_classes=N_CLASSES).to(device)
            sd = torch.load(entry["checkpoint"], map_location=device)["state_dict"]
            m.load_state_dict(sd)
            m.eval()
            models.append(m)
    else:
        summary = []
        for i, noise in enumerate(DEFAULT_NOISE_LEVELS):
            m = train_one_uav(
                uav_idx=i,
                noise_level=noise,
                train_targets=args.train_targets,
                val_targets=args.eval_targets,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )
            ckpt_path = ckpt_dir / f"uav{i}_geom_noise{noise:.2f}.pt"
            torch.save({"state_dict": m.state_dict(), "noise_level": noise},
                       ckpt_path)
            summary.append({"uav": i, "noise_level": noise,
                            "checkpoint": str(ckpt_path)})
            models.append(m)
        summary_path.write_text(json.dumps(summary, indent=2))

    print("\nCollecting softmaxes on shared evaluation set...")
    sm, lb = collect_softmaxes(
        models, val_targets=args.eval_targets,
        test_noise=args.test_noise,
        batch_size=args.batch_size, device=device,
    )
    print(f"  Got {sm.shape[0]} test targets across {sm.shape[1]} UAVs.")
    per_uav_acc = []
    for i in range(sm.shape[1]):
        preds = np.argmax(sm[:, i, :], axis=-1)
        per_uav_acc.append(float((preds == lb).mean()))
    print(f"  Per-UAV test accuracy: {[f'{a:.3f}' for a in per_uav_acc]}")

    cfg = ExperimentConfig(
        n_seeds=args.seeds,
        max_targets_per_seed=min(args.max_targets, sm.shape[0]),
    )
    print(f"Running fusion experiment ({cfg.n_seeds} seeds, "
          f"{cfg.max_targets_per_seed} targets/seed)...")
    results = run_experiment(sm, lb, cfg)

    df = summarize(
        results, n_classes=N_CLASSES,
        corrupted_agents=default_uav_jamming().jammed_agents,
        seed_size=cfg.max_targets_per_seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    sig_df = wilcoxon_pairwise(results, results["__labels__"].pred,
                               reference="D-MAKER")
    sig_path = out_path.with_name(out_path.stem + "_wilcoxon.csv")
    sig_df.to_csv(sig_path, index=False)

    print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nWilcoxon (D-MAKER vs distributed baselines):")
    print(sig_df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nResults written to {out_path}")
    print(f"Significance written to {sig_path}")


if __name__ == "__main__":
    main()
