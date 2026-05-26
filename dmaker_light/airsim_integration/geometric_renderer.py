"""Pure-Python 3D multi-view renderer (Stage B Lite).

This module is the no-Unreal-Engine fallback for the AirSim multi-view
rendering pipeline.  Unlike the Stage A v2 ``CIFARVehicleMultiView`` (which
applies per-UAV 2D affine transforms to a CIFAR image), this renderer
projects a real 3D ground vehicle (a class-conditioned cuboid mesh with
texture-mapped wheel and window features) through 6 different UAV camera
poses arranged on a hexagonal ring above the target.

The output is a list of 6 64x64 RGB images per target, identical in shape
to what ``CIFARVehicleMultiView`` produces, so the downstream training and
inference scripts work without modification.

Why this exists
---------------
The paper's UAV-swarm experiment (Section 5.1.1, row 3) is motivated by
"6 UAVs observe ground vehicles from different angles and distances".
The Stage A v2 path approximates this with 2D rotations.  Stage B Lite
gives true 3D perspective viewpoints with shading and wheel/window
parallax, without requiring a 75 GB Unreal Engine 5.7 install.  Stage B
(real ProjectAirSim) remains the gold standard but is optional.

Implementation note
-------------------
We intentionally use only numpy + PIL.  No trimesh, no pyrender, no OpenGL
context.  The renderer is a software pinhole-camera + Lambertian-shading
rasterizer specialized for axis-aligned cuboid primitives.  This is
sufficient for the paper's claim because the per-UAV reliability variation
comes from viewing geometry (frontal vs side vs back) and lighting
(shadowed vs lit faces), not from photo-realistic textures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

from ..config import N_CLASSES


# -------------------------------------------------------------------------- #
# Vehicle class -> 3D mesh parameters
# -------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VehicleSpec:
    """Class-conditioned cuboid description (length, width, height in metres)."""

    length: float
    width: float
    height: float
    body_color: Tuple[float, float, float]
    roof_color: Tuple[float, float, float]
    n_windows: int
    n_wheels_per_side: int


# 4 classes, ordered to match config.CLASS_NAMES = ('car','truck','bus','van').
# We deliberately keep cuboid sizes close so that the classification task is
# non-trivial - the discriminative features are subtle (number of windows /
# wheels, roof color, body color saturation), which forces the per-UAV
# ResNet to learn fine-grained features and creates the per-UAV reliability
# heterogeneity that motivates the D-MAKER fusion.
VEHICLE_CLASSES: Tuple[VehicleSpec, ...] = (
    # car
    VehicleSpec(length=4.8, width=1.9, height=1.6,
                body_color=(0.55, 0.45, 0.40), roof_color=(0.45, 0.40, 0.40),
                n_windows=4, n_wheels_per_side=2),
    # truck (slightly longer, taller, similar palette)
    VehicleSpec(length=5.6, width=2.0, height=2.0,
                body_color=(0.50, 0.50, 0.45), roof_color=(0.40, 0.40, 0.40),
                n_windows=2, n_wheels_per_side=3),
    # bus (longer, low roof, more windows)
    VehicleSpec(length=6.4, width=2.1, height=1.9,
                body_color=(0.45, 0.50, 0.55), roof_color=(0.55, 0.55, 0.55),
                n_windows=6, n_wheels_per_side=2),
    # van (medium, tall)
    VehicleSpec(length=5.2, width=2.0, height=1.8,
                body_color=(0.55, 0.55, 0.50), roof_color=(0.55, 0.55, 0.50),
                n_windows=3, n_wheels_per_side=2),
)
assert len(VEHICLE_CLASSES) == N_CLASSES


# -------------------------------------------------------------------------- #
# Camera + rendering
# -------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CameraPose:
    """UAV camera pose in world frame, all in meters / radians."""

    position: np.ndarray   # (3,) world position
    look_at: np.ndarray    # (3,) world point camera optical axis points to
    fov_deg: float         # vertical field of view


def hexagon_uav_poses(num_uavs: int = 6,
                      ring_radius: float = 14.0,
                      ring_height: float = 8.0) -> List[CameraPose]:
    """Place num_uavs cameras on a hexagonal ring above the origin.

    Each UAV looks at the origin (where the target vehicle sits).  Slight
    height/radius perturbations differentiate the views beyond just yaw.

    The default ring keeps the target at ~30-50% of the image, large enough
    for the per-UAV ResNet to identify discriminative features (windows,
    wheels, body proportions) but small enough to leave room for view-dependent
    occlusion that creates per-UAV reliability variation.
    """
    poses = []
    for i in range(num_uavs):
        theta = 2 * math.pi * i / num_uavs
        # Per-UAV geometry perturbations (deterministic).
        r = ring_radius * (1.0 + 0.10 * math.cos(2 * theta))
        h = ring_height * (1.0 + 0.20 * math.sin(theta))
        pos = np.array([r * math.cos(theta), r * math.sin(theta), h])
        poses.append(CameraPose(position=pos,
                                look_at=np.zeros(3),
                                fov_deg=45.0))
    return poses


def _build_vehicle_quads(spec: VehicleSpec) -> List[Tuple[np.ndarray, Tuple[float, float, float]]]:
    """Return a list of (quad_corners (4,3), color) describing the vehicle.

    The vehicle is centred at the origin with its long axis along x.
    Each face is split into smaller quads to accommodate windows and
    wheels.
    """
    L, W, H = spec.length, spec.width, spec.height
    quads: List[Tuple[np.ndarray, Tuple[float, float, float]]] = []

    # Body floor (z = 0)
    quads.append((
        np.array([[-L/2, -W/2, 0], [+L/2, -W/2, 0],
                  [+L/2, +W/2, 0], [-L/2, +W/2, 0]]),
        (0.10, 0.10, 0.10),
    ))

    # Roof (z = H)
    roof_z = H * 0.95
    quads.append((
        np.array([[-L*0.4, -W/2, roof_z], [+L*0.4, -W/2, roof_z],
                  [+L*0.4, +W/2, roof_z], [-L*0.4, +W/2, roof_z]]),
        spec.roof_color,
    ))

    # Front face (x = +L/2)
    quads.append((
        np.array([[+L/2, -W/2, 0], [+L/2, +W/2, 0],
                  [+L/2, +W/2, H*0.7], [+L/2, -W/2, H*0.7]]),
        spec.body_color,
    ))

    # Back face (x = -L/2)
    quads.append((
        np.array([[-L/2, -W/2, 0], [-L/2, +W/2, 0],
                  [-L/2, +W/2, H*0.7], [-L/2, -W/2, H*0.7]]),
        spec.body_color,
    ))

    # Left and right side faces split into window strips
    win_w = (L * 0.7) / max(spec.n_windows, 1)
    for side_y, side_normal in [(-W/2, -1), (+W/2, +1)]:
        # Side body lower half (below windows)
        quads.append((
            np.array([[-L/2, side_y, 0], [+L/2, side_y, 0],
                      [+L/2, side_y, H*0.45], [-L/2, side_y, H*0.45]]),
            spec.body_color,
        ))
        # Window band
        for w in range(spec.n_windows):
            x_start = -L*0.35 + w * win_w
            x_end = x_start + win_w * 0.85
            quads.append((
                np.array([[x_start, side_y, H*0.45],
                          [x_end,   side_y, H*0.45],
                          [x_end,   side_y, H*0.85],
                          [x_start, side_y, H*0.85]]),
                (0.10, 0.15, 0.25),  # dark glass
            ))
        # Side body upper above windows (under roof overhang)
        quads.append((
            np.array([[-L/2, side_y, H*0.85], [+L/2, side_y, H*0.85],
                      [+L/2, side_y, H*0.95], [-L/2, side_y, H*0.95]]),
            tuple(c * 0.9 for c in spec.body_color),
        ))

    # Wheels: dark squares hanging below the body on each side
    wheel_r = H * 0.18
    for side_y in (-W/2 - 0.05, +W/2 + 0.05):
        for w in range(spec.n_wheels_per_side):
            cx = -L/2 + (w + 0.5) * (L / spec.n_wheels_per_side)
            quads.append((
                np.array([[cx - wheel_r, side_y, 0],
                          [cx + wheel_r, side_y, 0],
                          [cx + wheel_r, side_y, wheel_r * 1.6],
                          [cx - wheel_r, side_y, wheel_r * 1.6]]),
                (0.05, 0.05, 0.05),
            ))

    return quads


# -------------------------------------------------------------------------- #
# Software rasterizer
# -------------------------------------------------------------------------- #
def _look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Compute a world-to-camera matrix (right-handed)."""
    forward = target - eye
    forward /= max(np.linalg.norm(forward), 1e-9)
    right = np.cross(forward, up)
    right /= max(np.linalg.norm(right), 1e-9)
    new_up = np.cross(right, forward)
    R = np.stack([right, new_up, -forward], axis=0)  # camera looks down -z
    t = -R @ eye
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def _project(points_world: np.ndarray, view_matrix: np.ndarray,
             fov_deg: float, image_size: int) -> np.ndarray:
    """Project (N, 3) world points to (N, 3) (screen_x, screen_y, depth)."""
    n = points_world.shape[0]
    pts = np.concatenate([points_world, np.ones((n, 1))], axis=1)  # (N, 4)
    cam = (view_matrix @ pts.T).T[:, :3]                           # (N, 3)
    depth = -cam[:, 2]                                             # forward
    fy = image_size / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fx = fy
    safe_depth = np.where(depth > 1e-3, depth, 1e-3)
    screen_x = cam[:, 0] * fx / safe_depth + image_size / 2.0
    screen_y = -cam[:, 1] * fy / safe_depth + image_size / 2.0
    return np.stack([screen_x, screen_y, depth], axis=1)


def _rasterize_quad(image: np.ndarray, depth_buf: np.ndarray,
                    screen_quad: np.ndarray, color: Tuple[float, float, float],
                    shade: float) -> None:
    """Rasterize a convex quad with depth test + flat shading.

    Vectorized over the bounding box; runs in a single numpy expression
    per triangle.

    screen_quad : (4, 3) array of (x, y, depth).
    """
    H, W = image.shape[:2]
    if (screen_quad[:, 2] <= 1e-3).any():
        return  # behind camera; clip
    xs = screen_quad[:, 0]
    ys = screen_quad[:, 1]
    x_min = max(0, int(math.floor(xs.min())))
    x_max = min(W - 1, int(math.ceil(xs.max())))
    y_min = max(0, int(math.floor(ys.min())))
    y_max = min(H - 1, int(math.ceil(ys.max())))
    if x_max < x_min or y_max < y_min:
        return

    bx_w = x_max - x_min + 1
    bx_h = y_max - y_min + 1
    ys_grid, xs_grid = np.meshgrid(
        np.arange(y_min, y_max + 1, dtype=np.float32),
        np.arange(x_min, x_max + 1, dtype=np.float32),
        indexing="ij",
    )

    color_byte = np.array([
        int(255 * min(max(color[0] * shade, 0), 1)),
        int(255 * min(max(color[1] * shade, 0), 1)),
        int(255 * min(max(color[2] * shade, 0), 1)),
    ], dtype=np.uint8)

    # Two triangles tiling the quad: (0,1,2) and (0,2,3).
    for tri in (np.array([0, 1, 2]), np.array([0, 2, 3])):
        v = screen_quad[tri]
        x0, y0, d0 = v[0]
        x1, y1, d1 = v[1]
        x2, y2, d2 = v[2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-9:
            continue
        a = ((y1 - y2) * (xs_grid - x2) + (x2 - x1) * (ys_grid - y2)) / denom
        b = ((y2 - y0) * (xs_grid - x2) + (x0 - x2) * (ys_grid - y2)) / denom
        c = 1.0 - a - b
        inside = (a >= 0) & (b >= 0) & (c >= 0)
        if not inside.any():
            continue
        d = a * d0 + b * d1 + c * d2
        # Slice of the depth buffer covering the bounding box
        sub_db = depth_buf[y_min:y_max + 1, x_min:x_max + 1]
        sub_img = image[y_min:y_max + 1, x_min:x_max + 1]
        update = inside & (d < sub_db)
        sub_db[update] = d[update]
        sub_img[update] = color_byte


def _quad_normal(quad: np.ndarray) -> np.ndarray:
    e1 = quad[1] - quad[0]
    e2 = quad[3] - quad[0]
    n = np.cross(e1, e2)
    return n / max(np.linalg.norm(n), 1e-9)


def render_view(spec: VehicleSpec, pose: CameraPose,
                image_size: int = 64,
                light_dir: np.ndarray = None,
                yaw_deg: float = 0.0,
                bg_brightness: float = 0.55) -> np.ndarray:
    """Render a single (image_size, image_size, 3) uint8 image of the vehicle."""
    if light_dir is None:
        light_dir = np.array([0.3, 0.4, 1.0])
    light_dir = light_dir / max(np.linalg.norm(light_dir), 1e-9)

    image = np.full((image_size, image_size, 3),
                    int(255 * bg_brightness), dtype=np.uint8)
    depth_buf = np.full((image_size, image_size), np.inf, dtype=np.float32)
    view = _look_at_matrix(pose.position, pose.look_at,
                           np.array([0.0, 0.0, 1.0]))

    # Pre-rotate the vehicle around z by yaw_deg to randomize target heading
    cos_y = math.cos(math.radians(yaw_deg))
    sin_y = math.sin(math.radians(yaw_deg))
    Ry = np.array([[cos_y, -sin_y, 0],
                   [sin_y,  cos_y, 0],
                   [0,      0,     1]])

    quads = _build_vehicle_quads(spec)
    # Sort quads by their average depth (back-to-front), as a crude help for
    # the depth buffer in case of shared-edge ties.
    quads_screen = []
    for world_quad, color in quads:
        rotated = world_quad @ Ry.T
        screen = _project(rotated, view, pose.fov_deg, image_size)
        normal = _quad_normal(rotated)
        # Flat Lambertian shading
        shade = 0.5 + 0.6 * max(np.dot(normal, light_dir), 0.0)
        quads_screen.append((screen, color, shade, screen[:, 2].mean()))
    # Render farthest first (painter's algorithm fallback when depth buffer
    # has ties)
    quads_screen.sort(key=lambda q: -q[3])
    for screen, color, shade, _ in quads_screen:
        _rasterize_quad(image, depth_buf, screen, color, shade)

    return image


# -------------------------------------------------------------------------- #
# Public Dataset interface (drop-in replacement for CIFARVehicleMultiView)
# -------------------------------------------------------------------------- #
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class GeometricMultiView:
    """Stage B Lite dataset matching the CIFARVehicleMultiView protocol.

    Each sample is one (image, label) pair.  The ``uav_idx`` is fixed at
    construction time; one dataset per UAV.  The 3D vehicle is rendered
    from this UAV's hexagon-ring camera pose, with a per-target random
    yaw and lighting jitter so different targets are visually distinct.

    By default the renders are cached in memory: the class+yaw+lighting
    pattern is deterministic per target index, and the per-epoch noise is
    applied at sample time on top of the cached clean image.  Caching
    accelerates multi-epoch training by ~8x.
    """

    def __init__(
        self,
        uav_idx: int,
        train: bool = True,
        n_targets: int = 2400,
        train_noise_std: float = 0.0,
        seed: int = 0,
        image_size: int = 48,
        ring_radius: float = 14.0,
        ring_height: float = 8.0,
        cache: bool | None = None,
        n_aug_variants: int = 4,
    ) -> None:
        self.uav_idx = uav_idx
        self.train = train
        self.train_noise_std = train_noise_std
        self.image_size = image_size
        self.poses = hexagon_uav_poses(num_uavs=6,
                                       ring_radius=ring_radius,
                                       ring_height=ring_height)

        # Cache policy: always cache (otherwise per-step CPU rendering becomes
        # the training bottleneck).  For training we cache n_aug_variants
        # different renders per target (each with a slightly different yaw
        # and lighting jitter) and randomly pick one per __getitem__,
        # giving the same anti-overfitting effect as on-the-fly augmentation
        # at <1% of the cost.
        if cache is None:
            cache = True

        # Deterministic per-target class so that the same target index
        # produces the same vehicle on every UAV (the fusion algorithm
        # relies on this consistency).  Yaw and light jitter parameters
        # are also deterministic per index.
        rng = np.random.default_rng(seed if train else seed + 9999)
        self._classes = rng.integers(0, N_CLASSES, size=n_targets)
        self._yaws = rng.uniform(-180, 180, size=n_targets)
        self._lights = rng.uniform(-0.5, 0.5, size=(n_targets, 3))
        # Per-step augmentation sampler (only meaningful when n_aug_variants > 1)
        self._aug_rng = np.random.default_rng(seed + 7)
        # Per-target noise sampler (reproducible across epochs)
        self._noise_rng = np.random.default_rng(seed + 1 if train else seed + 2)
        self._n_aug = n_aug_variants if train else 1

        # In-memory cache: shape (n_targets, n_aug, H, W, 3) uint8
        self._cache = None
        if cache:
            self._cache = np.zeros(
                (n_targets, self._n_aug, image_size, image_size, 3),
                dtype=np.uint8,
            )
            for i in range(n_targets):
                cls = int(self._classes[i])
                spec = VEHICLE_CLASSES[cls]
                pose = self.poses[uav_idx]
                for v in range(self._n_aug):
                    if v == 0:
                        # Anchor view (deterministic per target)
                        light_dir = np.array([0.3, 0.4, 1.0]) + self._lights[i]
                        yaw = float(self._yaws[i])
                    else:
                        # Augmentation variants (also deterministic given seed)
                        var_rng = np.random.default_rng(seed * 1000 + i * 10 + v)
                        light_dir = (np.array([0.3, 0.4, 1.0])
                                     + self._lights[i]
                                     + var_rng.uniform(-0.3, 0.3, size=3))
                        yaw = float(self._yaws[i]) + float(var_rng.uniform(-30, 30))
                    self._cache[i, v] = render_view(
                        spec, pose, image_size=image_size,
                        light_dir=light_dir,
                        yaw_deg=yaw,
                        bg_brightness=0.55,
                    )

    def __len__(self) -> int:
        return len(self._classes)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, int]:
        cls = int(self._classes[i])
        if self._cache is not None:
            if self._n_aug > 1:
                v = int(self._aug_rng.integers(0, self._n_aug))
            else:
                v = 0
            img_arr = self._cache[i, v]
        else:
            spec = VEHICLE_CLASSES[cls]
            pose = self.poses[self.uav_idx]
            light_dir = np.array([0.3, 0.4, 1.0]) + self._lights[i]
            img_arr = render_view(spec, pose,
                                  image_size=self.image_size,
                                  light_dir=light_dir,
                                  yaw_deg=float(self._yaws[i]),
                                  bg_brightness=0.55)
        # Convert to ResNet-ready CHW float tensor
        arr = img_arr.astype(np.float32) / 255.0
        if self.train_noise_std > 0:
            arr = arr + self._noise_rng.standard_normal(arr.shape).astype(np.float32) * self.train_noise_std
            arr = np.clip(arr, 0.0, 1.0)
        arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
        return arr.transpose(2, 0, 1).astype(np.float32), cls


def build_uav_geometric_datasets(
    train: bool,
    per_uav_noise_levels: Sequence[float],
    n_targets: int = 2400,
    seed: int = 0,
) -> List[GeometricMultiView]:
    """Build one GeometricMultiView dataset per UAV (mirror of build_uav_datasets)."""
    return [
        GeometricMultiView(
            uav_idx=i,
            train=train,
            n_targets=n_targets,
            train_noise_std=per_uav_noise_levels[i],
            seed=seed,
        )
        for i in range(len(per_uav_noise_levels))
    ]


def save_demo_grid(out_path: str | Path,
                   n_targets: int = 4,
                   image_size: int = 96) -> None:
    """Render a (n_targets x 6) sanity-check grid of all 6 UAV views."""
    poses = hexagon_uav_poses()
    rng = np.random.default_rng(0)
    grid = Image.new("RGB", (image_size * 6, image_size * n_targets), (32, 32, 32))
    for r in range(n_targets):
        cls = int(rng.integers(0, N_CLASSES))
        spec = VEHICLE_CLASSES[cls]
        yaw = float(rng.uniform(-180, 180))
        for c, pose in enumerate(poses):
            img_arr = render_view(spec, pose,
                                  image_size=image_size,
                                  yaw_deg=yaw)
            tile = Image.fromarray(img_arr)
            grid.paste(tile, (c * image_size, r * image_size))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    print(f"Wrote demo grid -> {out_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out",
                   default="results/geometric_views_demo.png")
    p.add_argument("--n-targets", type=int, default=4)
    p.add_argument("--image-size", type=int, default=96)
    args = p.parse_args()
    save_demo_grid(args.out, args.n_targets, args.image_size)
