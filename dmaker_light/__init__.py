"""D-MAKER: Distributed Evidential Reasoning for Interpretable Collaborative Inference.

This is the *full* reproduction package accompanying the paper.  See
``run_all.py`` (or ``run_all.cmd`` on Windows) for one-command reproduction
of every figure and table in Sections 5.1.1, 5.2, 5.3, 5.4, and 5.5.

The companion light-research edition is published as ``dmaker_night`` and
shares no source files with this package.
"""

__version__ = "1.0.0"

from .core.bpa import BPA
from .core.d_maker import DMaker, DMakerResult
from .core.maker import centralized_maker, initial_mass, pairwise_combine

__all__ = [
    "BPA",
    "DMaker",
    "DMakerResult",
    "centralized_maker",
    "initial_mass",
    "pairwise_combine",
    "__version__",
]
