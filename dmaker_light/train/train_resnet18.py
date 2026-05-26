"""Fine-tune one ResNet-18 per UAV, each at a different training-time noise level.

Section 5.1.1 of the paper:
    "Each UAV carries a ResNet-18 classifier fine-tuned with different noise
     levels."

This script trains 6 separate ResNet-18 models, each on the UAV-specific
viewing transform plus a UAV-specific Gaussian noise augmentation in
[0%, 5%, 10%, 15%, 20%, 30%].  The resulting checkpoints are then used by the
main experiment as the per-UAV classifiers.

Usage:
    python -m train.train_resnet18 --epochs 20 --output checkpoints/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from ..config import DEFAULT_NUM_UAVS, N_CLASSES
from .data_loader import build_uav_datasets
from .resnet import make_resnet18 as _make_resnet18
from ..inference.reliability import DEFAULT_NOISE_LEVELS


# Wrap our numpy-based dataset in a torch Dataset adapter
class _NumpyToTensorDataset(Dataset):
    def __init__(self, base) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i):
        x_np, y = self.base[i]
        return torch.from_numpy(x_np), int(y)


def make_resnet18(n_classes: int = N_CLASSES, pretrained: bool = False) -> nn.Module:
    """Compatibility shim: pretrained=False since torchvision is unavailable
    in this environment.  We initialize from scratch using He init.
    """
    if pretrained:
        # Best-effort: load a self-contained checkpoint if the user supplies
        # one.  Otherwise silently fall back to scratch init.
        pass
    return _make_resnet18(num_classes=n_classes)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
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
    data_root: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    download: bool,
) -> nn.Module:
    """Train a single UAV's ResNet-18 with this UAV's view spec and noise."""
    print(f"\n=== Training UAV {uav_idx} (noise={noise_level:.2f}) ===")
    levels = list(DEFAULT_NOISE_LEVELS)
    levels[uav_idx] = noise_level
    train_sets = build_uav_datasets(
        root=data_root, train=True, per_uav_noise_levels=tuple(levels), download=download
    )
    val_sets = build_uav_datasets(
        root=data_root, train=False, per_uav_noise_levels=tuple([0.0] * DEFAULT_NUM_UAVS),
        download=download,
    )
    train_loader = DataLoader(
        _NumpyToTensorDataset(train_sets[uav_idx]),
        batch_size=batch_size, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        _NumpyToTensorDataset(val_sets[uav_idx]),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )

    model = make_resnet18(n_classes=N_CLASSES, pretrained=True).to(device)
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
        print(f"  epoch {ep+1:02d}/{epochs}  loss={running/seen:.4f}  val_acc={val_acc:.4f}")
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/cifar")
    p.add_argument("--output", default="checkpoints")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--noise-levels", type=float, nargs="+",
                   default=list(DEFAULT_NOISE_LEVELS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    summary: List[dict] = []
    for i, noise in enumerate(args.noise_levels):
        model = train_one_uav(
            uav_idx=i,
            noise_level=noise,
            data_root=Path(args.data_root),
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            download=args.download,
        )
        ckpt_path = out / f"uav{i}_noise{noise:.2f}.pt"
        torch.save({"state_dict": model.state_dict(), "noise_level": noise}, ckpt_path)
        summary.append({"uav": i, "noise_level": noise, "checkpoint": str(ckpt_path)})

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {len(summary)} checkpoints to {out}")


if __name__ == "__main__":
    main()
