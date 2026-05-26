"""Project-wide constants that have no torch / torchvision dependency.

Keeping these in a leaf module lets ``run_uav_swarm`` and ``dry_run`` import
them without pulling in PyTorch, which is only needed for training and live
inference (``train.data_loader``, ``train.train_resnet18``).
"""

N_CLASSES: int = 4
CLASS_NAMES: tuple[str, ...] = ("car", "truck", "bus", "van")
DEFAULT_NUM_UAVS: int = 6
