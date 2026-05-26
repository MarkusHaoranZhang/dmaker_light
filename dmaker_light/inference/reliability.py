"""Per-agent base reliability assignment.

Section 5.1.1 of the paper assigns each UAV a ResNet-18 fine-tuned with one of
six different *training-time* noise levels.  At deployment, we treat the
training noise level as a proxy for the sensor's *intrinsic quality* and map
it to the initial reliability r_i^{(0)} via a monotonically decreasing
function.

For two UAVs additionally subjected to communication jamming, the reliability
is further multiplied by the jamming reliability floor (see ``topology/jamming.py``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


# Six noise levels used in the paper, one per UAV.
DEFAULT_NOISE_LEVELS: tuple[float, ...] = (0.00, 0.05, 0.10, 0.15, 0.20, 0.30)


def reliability_from_noise(noise_level: float, r_max: float = 0.95,
                           r_min: float = 0.50) -> float:
    """Map training-time noise level (in [0, 1]) to initial r_i.

    A simple linear interpolation: 0% noise -> r_max, 100% noise -> r_min.
    The choice of r_max < 1 reflects the paper's assumption r_i in [0, 1).
    """
    noise_level = float(np.clip(noise_level, 0.0, 1.0))
    return r_max - (r_max - r_min) * noise_level / 0.30


def initial_reliabilities(noise_levels: Sequence[float] = DEFAULT_NOISE_LEVELS,
                          ) -> list[float]:
    return [reliability_from_noise(n) for n in noise_levels]
