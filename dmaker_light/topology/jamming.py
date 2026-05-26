"""Communication jamming model.

Per Section 5.1.1 of the paper:
    "Artificial communication jamming is introduced on 2 UAVs to test
     robustness against reliability degradation."

We model jamming as a stochastic packet-drop process on the affected agents'
*outgoing* messages, combined with a multiplicative reduction of their nominal
reliability r_i.  Concretely:

    * For each jammed agent k and each time step t:
        - With probability ``drop_rate``, neighbors receive a *vacuous* BPA
          (all mass on Theta) instead of agent k's true distribution.
        - The agent's reported reliability is multiplied by
          ``reliability_floor`` (default 0.3), reflecting the operator's
          knowledge that the link is degraded.

This degradation is independent across time steps (Bernoulli per step) and
matches what a physical-layer adversary with unstable jamming power would
produce.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from ..core.bpa import BPA


@dataclass
class JammingPolicy:
    """Configuration for the jamming model used in the paper."""

    jammed_agents: Sequence[int]            # indices of jammed UAVs
    drop_rate: float = 0.6                  # P(packet dropped) per timestep
    reliability_floor: float = 0.3          # multiplicative cap on r_i

    def degrade_reliability(self, base_reliability: Sequence[float]) -> List[float]:
        """Apply the multiplicative reliability floor to jammed agents."""
        out = list(map(float, base_reliability))
        for k in self.jammed_agents:
            out[k] = out[k] * self.reliability_floor
        return out

    def transmit(
        self,
        bpas: Sequence[BPA],
        rng: np.random.Generator,
    ) -> List[BPA]:
        """Apply per-timestep packet drop to jammed agents' outputs.

        A dropped packet is replaced by a vacuous BPA (full mass on Theta),
        which is the maximum-entropy / 'no information' message and is the
        natural representation of a missing observation in MAKER-style
        evidence reasoning.  This conservative replacement is what allows
        D-MAKER to recover gracefully from intermittent jamming, as discussed
        in Section 5.5 of the paper.
        """
        out: List[BPA] = []
        for i, b in enumerate(bpas):
            if i in self.jammed_agents and rng.random() < self.drop_rate:
                out.append(BPA.vacuous(b.n_classes))
            else:
                out.append(b)
        return out


def default_uav_jamming(rng_seed: int = 0) -> JammingPolicy:
    """Default jamming setup used in the paper: UAVs #4 and #5 are jammed.

    These are the indices that minimize swarm diameter impact (still leaves a
    connected graph) while exposing two non-adjacent agents on the hexagon
    ring to communication degradation, matching a realistic spot-jamming
    scenario.
    """
    return JammingPolicy(
        jammed_agents=(4, 5),
        drop_rate=0.6,
        reliability_floor=0.3,
    )
