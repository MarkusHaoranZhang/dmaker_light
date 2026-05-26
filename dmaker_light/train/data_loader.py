"""Multi-view ground-vehicle dataset for the simulated UAV swarm experiment.

The paper specifies "6 UAVs observe ground vehicles from different angles and
distances".  We support two data sources:

1. ProjectAirSim renders (Stage B, optional)
   Multi-view images captured by the AirSim simulation.  See
   ``airsim_integration/collect_multiview.py``.

2. Synthetic multi-view CIFAR-vehicles (Stage A, default)
   We extract the four vehicle classes from CIFAR-10
   ('automobile', 'truck') and add derived 'bus' / 'van' categories by
   applying class-specific affine transforms to trucks.  In a paper-grade
   pipeline this would be CompCars or BoxCars, but CIFAR-vehicles allows us
   to fully reproduce the experiment without downloading hundreds of GB of
   data.  All transforms are deterministic in the seed so results are
   reproducible.

The output is a tensor of shape (N_targets, L_uavs, C, H, W) where L_uavs = 6.
Each UAV sees the same target through a different view + reliability
characterization.

Implementation note:
    We deliberately avoid torchvision because that package is fragile across
    PyTorch nightly builds.  We download CIFAR-10 directly from cs.toronto.edu
    (the canonical mirror used by torchvision) and parse the standard pickle
    format using only the Python standard library + numpy + PIL.
"""

from __future__ import annotations

import os
import pickle
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from ..config import CLASS_NAMES, DEFAULT_NUM_UAVS, N_CLASSES

# CIFAR-10 source (same archive that torchvision points to)
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_DIR_NAME = "cifar-10-batches-py"


@dataclass
class ViewSpec:
    """How each UAV transforms the target image (per-UAV deterministic view)."""

    angle_deg: float
    zoom: float
    brightness: float
    noise_std: float


def hexagon_view_specs(num_uavs: int = DEFAULT_NUM_UAVS) -> List[ViewSpec]:
    """6 UAVs around a hexagon -> 6 view orientations 60 degrees apart."""
    specs = []
    for i in range(num_uavs):
        angle = i * (360.0 / num_uavs)
        zoom = 1.0 + 0.05 * np.cos(2 * np.pi * i / num_uavs)
        brightness = 1.0 + 0.10 * np.sin(2 * np.pi * i / num_uavs)
        specs.append(
            ViewSpec(angle_deg=angle, zoom=zoom, brightness=brightness, noise_std=0.02)
        )
    return specs


# -------------------------------------------------------------------------- #
# CIFAR-10 download / parse without torchvision
# -------------------------------------------------------------------------- #
def _ensure_cifar10(root: Path) -> Path:
    cifar_dir = root / CIFAR10_DIR_NAME
    if cifar_dir.exists():
        return cifar_dir
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"  Downloading CIFAR-10 (~170 MB) to {archive} ...", flush=True)
        urllib.request.urlretrieve(CIFAR10_URL, archive)
    print(f"  Extracting CIFAR-10 to {root} ...", flush=True)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(root)
    return cifar_dir


def _load_cifar_split(cifar_dir: Path, train: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Return (images, labels) where images are (N, 32, 32, 3) uint8."""
    if train:
        files = [cifar_dir / f"data_batch_{i}" for i in range(1, 6)]
    else:
        files = [cifar_dir / "test_batch"]
    imgs_list = []
    labels_list = []
    for f in files:
        with open(f, "rb") as fh:
            d = pickle.load(fh, encoding="latin1")
        data = d["data"]            # (N, 3072) uint8
        labels = d["labels"]        # list of int
        data = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        imgs_list.append(data)
        labels_list.extend(labels)
    return np.concatenate(imgs_list, axis=0), np.asarray(labels_list, dtype=np.int64)


# -------------------------------------------------------------------------- #
# Per-UAV view transform implemented in pure PIL
# -------------------------------------------------------------------------- #
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _apply_view(img: Image.Image, spec: ViewSpec) -> Image.Image:
    """Resize -> centre crop -> rotate -> brightness -> rescale.

    All steps are deterministic given the spec; no torchvision required.
    """
    img = img.resize((72, 72), Image.BILINEAR)
    # centre-crop to 64x64
    left = (72 - 64) // 2
    img = img.crop((left, left, left + 64, left + 64))
    # deterministic rotation
    img = img.rotate(spec.angle_deg, resample=Image.BILINEAR)
    # brightness
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.clip(arr * spec.brightness, 0.0, 1.0)
    img = Image.fromarray((arr * 255).astype(np.uint8))
    # zoom (resize + centre crop)
    new_size = max(int(64 * spec.zoom), 32)
    img = img.resize((new_size, new_size), Image.BILINEAR)
    if new_size > 64:
        left = (new_size - 64) // 2
        img = img.crop((left, left, left + 64, left + 64))
    elif new_size < 64:
        new_img = Image.new("RGB", (64, 64), (0, 0, 0))
        offset = (64 - new_size) // 2
        new_img.paste(img, (offset, offset))
        img = new_img
    return img


def _apply_class_distortion(img: Image.Image, cls: int) -> Image.Image:
    """Distinguish bus / van / truck via class-specific deformation."""
    if cls == 2:  # bus -> stretch horizontally
        new_w = int(img.size[0] * 1.4)
        img = img.resize((new_w, img.size[1]), Image.BILINEAR)
    elif cls == 3:  # van -> compress horizontally
        new_w = int(img.size[0] * 0.8)
        img = img.resize((new_w, img.size[1]), Image.BILINEAR)
    return img


def _img_to_tensor(img: Image.Image, train_noise_std: float, rng) -> np.ndarray:
    """PIL Image (HWC, uint8) -> CHW float32 normalized."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if train_noise_std > 0:
        arr = arr + rng.standard_normal(arr.shape).astype(np.float32) * train_noise_std
        arr = np.clip(arr, 0.0, 1.0)
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    return arr.transpose(2, 0, 1)  # CHW


# -------------------------------------------------------------------------- #
# Public Dataset class (numpy-only, can be wrapped in a torch DataLoader)
# -------------------------------------------------------------------------- #
class CIFARVehicleMultiView:
    """Wrap CIFAR-10's vehicle classes into a 4-class multi-view dataset.

    Implements the torch.utils.data.Dataset protocol (__len__, __getitem__)
    but does not require torch at construction time.  Items returned are
    (image_tensor: np.ndarray (C, H, W), label: int).
    """

    def __init__(
        self,
        root: str | Path,
        view_spec: ViewSpec,
        train: bool = True,
        train_noise_std: float = 0.0,
        download: bool = True,
    ) -> None:
        cifar_dir = _ensure_cifar10(Path(root)) if download else Path(root) / CIFAR10_DIR_NAME
        self.images, self.cifar_labels = _load_cifar_split(cifar_dir, train)
        # CIFAR-10: class 1 = automobile, 9 = truck.  We map automobile -> car
        # (target class 0) and truck -> truck/bus/van (target classes 1/2/3).
        self.items: List[Tuple[int, int]] = []  # (cifar_index, target_class)
        for idx, label in enumerate(self.cifar_labels):
            if label == 1:
                self.items.append((idx, 0))    # car
            elif label == 9:
                self.items.append((idx, 1))    # truck
                self.items.append((idx, 2))    # bus (deformed truck)
                self.items.append((idx, 3))    # van (deformed truck)
        # Balance the four classes
        rng = np.random.default_rng(0 if train else 1)
        per_class: dict[int, list[Tuple[int, int]]] = {c: [] for c in range(N_CLASSES)}
        for cifar_idx, cls in self.items:
            per_class[cls].append((cifar_idx, cls))
        n = min(len(v) for v in per_class.values())
        balanced: List[Tuple[int, int]] = []
        for cls in range(N_CLASSES):
            idxs = rng.permutation(len(per_class[cls]))[:n]
            balanced.extend(per_class[cls][i] for i in idxs)
        rng.shuffle(balanced)
        self.items = balanced
        self.view_spec = view_spec
        self.train_noise_std = train_noise_std
        # rng for noise sampling (different per epoch effectively if we
        # spawn a fresh rng each time; here we keep it deterministic per dataset)
        self._noise_rng = np.random.default_rng(seed=42 if train else 43)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, int]:
        cifar_idx, cls = self.items[i]
        img_arr = self.images[cifar_idx]
        img = Image.fromarray(img_arr)
        img = _apply_class_distortion(img, cls)
        img = _apply_view(img, self.view_spec)
        x = _img_to_tensor(img, self.train_noise_std, self._noise_rng)
        return x.astype(np.float32), int(cls)


def build_uav_datasets(
    root: str | Path,
    train: bool,
    per_uav_noise_levels: Tuple[float, ...],
    download: bool = True,
) -> List[CIFARVehicleMultiView]:
    """Build one dataset per UAV with that UAV's specific view + noise level."""
    specs = hexagon_view_specs(len(per_uav_noise_levels))
    return [
        CIFARVehicleMultiView(
            root=root,
            view_spec=specs[i],
            train=train,
            train_noise_std=per_uav_noise_levels[i],
            download=download,
        )
        for i in range(len(per_uav_noise_levels))
    ]


# CLI for warm-up download
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/cifar")
    args = p.parse_args()
    Path(args.root).mkdir(parents=True, exist_ok=True)
    _ensure_cifar10(Path(args.root))
    print("CIFAR-10 ready at", args.root)
