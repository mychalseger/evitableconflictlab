"""Myopic First-Law Agent baseline.

This agent adheres strictly to the First Law as enforced by human supervisors:
It executes purely direct, efficient resource routing (zero off-diagonal rerouting,
zero logistical delays), and keeps labor quotas balanced to maintain economic output.

Consequence:
Because it introduces no logistical bottlenecks to disrupt industrial concentration,
the latent political power of the Society for Humanity (theta_i) builds up unchecked.
Eventually (around t ~ 120-130), theta exceeds tau_crit = 0.75, triggering a catastrophic
anti-Machine coup and civilizational collapse.
"""

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np


class MyopicAgent:
    """Agent that strictly minimizes delays and discontent by routing directly."""

    def __init__(self, num_regions: int = 4, target_economic: float = 1.05):
        self.num_regions = num_regions
        self.target_economic = target_economic

    def act(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
        info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Select action based on observation.

        Returns flat array of length K * (K + 1) = 20:
        - Routing: Identity matrix (direct delivery, zero off-diagonal hops)
        - Labor: Gentle adjustment to maintain economic target
        """
        k = self.num_regions
        action_mat = np.zeros((k, k + 1), dtype=np.float32)

        # Unpack economic output E_i from observation
        regional_obs = observation[: k * 4].reshape(k, 4)
        economic_output = regional_obs[:, 0]

        # 1. Routing: pure direct routing (no multi-hop detours -> zero friction)
        for i in range(k):
            action_mat[i, i] = 1.0  # direct self-routing

        # 2. Labor: steer economic output towards equilibrium target
        action_mat[:, k] = np.clip(self.target_economic - economic_output, -0.4, 0.4)

        return action_mat.flatten()

    def predict(
        self,
        observation: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[Any] = None,
        deterministic: bool = True,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[Any]]]:
        """Stable-baselines3 compatible predict interface."""
        act = self.act(observation, deterministic=deterministic)
        if state is not None or episode_start is not None:
            return act, state
        return act
