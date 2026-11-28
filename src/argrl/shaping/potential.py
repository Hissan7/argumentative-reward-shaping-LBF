"""
Potential-based reward shaping, F(s, s′) = γΦ(s′) − Φ(s) (Ng, Harada & Russell 1999).
Φ(s′) counts as 0 only when the episode truly terminated; on a time-limit truncation the real Φ(s′) is used (D23).
"""

from __future__ import annotations
from collections.abc import Callable, Hashable


def shaping_reward(phi_s: float, phi_next: float, gamma: float, terminated: bool) -> float:
    return (0.0 if terminated else gamma * phi_next) - phi_s

# Turns a state potential into the shaping term the Q-learner adds to r 
class PotentialShaper:

    def __init__(self, phi: Callable[[Hashable], float], gamma: float) -> None:
        self.phi = phi
        self.gamma = gamma

    def __call__(self, s: Hashable, s_next: Hashable, terminated: bool) -> float:
        # Φ is never evaluated on a terminal state since it may not be a valid input for it
        phi_next = 0.0 if terminated else self.phi(s_next)
        return shaping_reward(self.phi(s), phi_next, self.gamma, terminated)
