"""Convert classifier outputs into MAKER evidential elements.

Each UAV's ResNet-18 produces a softmax vector over the n_classes vehicle
categories.  Following the MAKER evidence acquisition model (Eq. (1)-(3)),
we convert this into a basic probability assignment by:

    1. Treating the softmax mass as the agent's local belief on singletons.
    2. Allocating a residual mass on Theta proportional to (1 - max(softmax)).
       This residual represents *ambiguity*: when the classifier is uncertain
       (no class dominates), more mass is preserved on Theta and will be
       conjunctively redistributed during fusion.

This is a deliberate, semantically grounded discounting scheme that ties the
classifier's confidence to the BPA's residual support, consistent with the
MAKER ERPS construction.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.bpa import BPA, full_frame_mask, num_subsets, singleton_mask


def softmax_to_bpa(softmax: np.ndarray, theta_share: float = 0.2) -> BPA:
    """Convert a softmax vector into a BPA on singletons + Theta.

    Parameters
    ----------
    softmax : np.ndarray of shape (n_classes,)
        Classifier output, summing to 1.
    theta_share : float
        Maximum fraction of mass moved to Theta when the classifier is
        completely uncertain (uniform softmax).  When the softmax is fully
        concentrated, no mass moves to Theta.

        Concretely, we use:

            uncertainty = 1 - max(softmax)              in [0, 1 - 1/n]
            theta_mass  = theta_share * uncertainty / (1 - 1/n)
            singleton_i = (1 - theta_mass) * softmax[i]
    """
    softmax = np.asarray(softmax, dtype=np.float64)
    n = softmax.size
    if not np.isclose(softmax.sum(), 1.0, atol=1e-3):
        softmax = softmax / softmax.sum()

    max_p = float(softmax.max())
    # Normalize uncertainty to [0, 1]: uniform -> 1, one-hot -> 0
    if n > 1:
        uncertainty = (1.0 - max_p) / (1.0 - 1.0 / n)
    else:
        uncertainty = 0.0
    theta_mass = float(np.clip(theta_share * uncertainty, 0.0, 0.95))

    m = np.zeros(num_subsets(n), dtype=np.float64)
    for k in range(n):
        m[singleton_mask(k)] = (1.0 - theta_mass) * softmax[k]
    m[full_frame_mask(n)] = theta_mass
    return BPA(n, m)


def softmax_batch_to_bpas(
    batch: np.ndarray, theta_share: float = 0.2
) -> list[BPA]:
    """Convert a (L, n_classes) batch of softmaxes to L BPAs."""
    return [softmax_to_bpa(batch[i], theta_share=theta_share) for i in range(batch.shape[0])]


def variable_weights_uniform(n_classes: int) -> np.ndarray:
    """State-independent variable weights: w_{theta,i} = 1 for all theta.

    Returns an array of length 2**n_classes (one weight per powerset element).
    Used as the default in our experiments; per-class quality differences are
    captured through reliability r_i^{(t)} instead.
    """
    return np.ones(num_subsets(n_classes), dtype=np.float64)
