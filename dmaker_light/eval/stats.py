"""Statistical significance testing.

We use the Wilcoxon signed-rank test at alpha = 0.05 as specified in
Section 5.1.4 of the paper.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import wilcoxon


def wilcoxon_compare(
    a: Sequence[float],
    b: Sequence[float],
    alpha: float = 0.05,
) -> tuple[float, bool]:
    """Wilcoxon signed-rank test on paired samples.

    Returns
    -------
    p_value : float
    significant : bool
        True if a is significantly better (greater) than b at level alpha.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Inputs must have matching length")
    diff = a - b
    if np.allclose(diff, 0):
        return 1.0, False
    try:
        _, p = wilcoxon(a, b, alternative="greater", zero_method="wilcox")
    except ValueError:
        return 1.0, False
    return float(p), bool(p < alpha)
