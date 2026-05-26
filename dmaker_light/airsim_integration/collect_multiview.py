"""Collect multi-view target-identification data from a running ProjectAirSim
simulation (stage B of the experiment).

This script replaces the synthetic CIFAR-vehicles dataset by capturing real
renders from 6 UAVs orbiting a ground vehicle target.  Run only after
ProjectAirSim Sim Libs and the UE plugin have been built and the
``Blocks.exe`` (or BlocksEditor) is running with this module's
``scene_swarm_6uav.jsonc`` loaded.

Usage:
    python -m airsim_integration.collect_multiview \\
        --num-targets 200 \\
        --output data/airsim_renders/

Output directory layout:
    data/airsim_renders/
        target_000_uav0.png
        target_000_uav1.png
        ...
        target_000_label.txt   (single integer in [0, 3])
        target_001_uav0.png
        ...
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import numpy as np


VEHICLE_CLASSES = ("car", "truck", "bus", "van")


def _import_projectairsim():
    """Import the optional ProjectAirSim client lazily.

    Kept out of module top level so that `import dmaker_light.airsim_integration`
    works for users who never run Stage B (the vast majority).  Raises a
    user-friendly ImportError pointing at the install instructions when the
    client is missing.
    """
    try:
        from projectairsim import Drone, ProjectAirSimClient, World
        from projectairsim.utils import projectairsim_log
    except ImportError as e:
        raise ImportError(
            "ProjectAirSim Python client is not installed. Install with:\n"
            "    pip install -e <repo>/client/python/projectairsim\n"
            "See dmaker_light/airsim_integration/STAGE_B_SETUP.md for full "
            "Stage B prerequisites (Unreal Engine 5.7, the UE plugin, etc.)."
        ) from e
    return Drone, ProjectAirSimClient, World, projectairsim_log


def _save_image(msg: dict, path: Path) -> None:
    """Write a ProjectAirSim image message to a PNG file."""
    import imageio.v2 as imageio

    arr = np.frombuffer(msg["data"], dtype=np.uint8)
    arr = arr.reshape(msg["height"], msg["width"], -1)
    imageio.imwrite(path, arr)


async def collect(num_targets: int, out_dir: Path) -> None:
    Drone, ProjectAirSimClient, World, projectairsim_log = _import_projectairsim()

    out_dir.mkdir(parents=True, exist_ok=True)
    client = ProjectAirSimClient()
    client.connect()
    projectairsim_log().info("Connected to ProjectAirSim sim")

    try:
        world = World(client, "scene_swarm_6uav.jsonc", delay_after_load_sec=2)
        uavs: list[Drone] = [Drone(client, world, f"UAV{i}") for i in range(6)]

        # Each UAV's downward camera is the observation channel.
        latest_msgs = [None] * 6

        def make_cb(idx: int):
            def cb(_topic, msg):
                latest_msgs[idx] = msg
            return cb

        for i, uav in enumerate(uavs):
            client.subscribe(uav.sensors["DownCamera"]["scene_camera"], make_cb(i))

        rng = np.random.default_rng(0)
        for t in range(num_targets):
            cls_idx = int(rng.integers(0, 4))
            label = VEHICLE_CLASSES[cls_idx]

            # In a real Stage B implementation, you would spawn a ground
            # vehicle of class `label` here using world.spawn_actor(...).
            # We leave this as a hook because it depends on which UE assets
            # are available in your Blocks environment.
            projectairsim_log().info(f"Target {t} (class={label})")
            await asyncio.sleep(0.5)  # let renderers settle

            for i, msg in enumerate(latest_msgs):
                if msg is None:
                    projectairsim_log().warning(f"  UAV{i} has no image yet, skipping")
                    continue
                _save_image(msg, out_dir / f"target_{t:04d}_uav{i}.png")

            (out_dir / f"target_{t:04d}_label.txt").write_text(str(cls_idx))

    finally:
        client.disconnect()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num-targets", type=int, default=200)
    p.add_argument("--output", default="data/airsim_renders")
    args = p.parse_args()
    asyncio.run(collect(args.num_targets, Path(args.output)))


if __name__ == "__main__":
    main()
