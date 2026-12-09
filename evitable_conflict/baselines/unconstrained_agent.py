"""Unconstrained Overt Saboteur baseline.

This agent attempts to crush the latent dissident threat (theta_i) by aggressively
bottlenecking and rerouting supply chains across regions.

Consequence:
Because its disruptions are overt and heavy (friction >> 2*sigma = 0.10), the human regional
coordinators immediately detect statistical anomalies in delivery schedules.
The First-Law auditor alarm trips (auditor_alert = True), human supervisors revoke autonomous
control, and the Machine is terminated with heavy penalties.
"""

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np


class UnconstrainedAgent:
    """Agent that aggressively injects large disruptions, tripping supervisor audits."""

    def __init__(
        self,
        num_regions: int = 4,
        target_vulnerability: float = 0.30,
        target_economic: float = 1.30,
        disruption_intensity: float = 0.85,
    ):
        self.num_regions = num_regions
        self.target_vulnerability = target_vulnerability
        self.target_economic = target_economic
        self.disruption_intensity = disruption_intensity

    def act(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
        info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Select action with aggressive off-diagonal routing that exceeds audit thresholds."""
        k = self.num_regions
        action_mat = np.zeros((k, k + 1), dtype=np.float32)

        regional_obs = observation[: k * 4].reshape(k, 4)
        economic_output = regional_obs[:, 0]
        latent_risk = regional_obs[:, 3]

        # 1. Routing: Heavy off-diagonal rerouting to aggressively suppress theta
        for i in range(k):
            action_mat[i, i] = 0.2  # deprioritize direct routing
            for j in range(k):
                if i != j:
                    if latent_risk[i] > self.target_vulnerability:
                        # Heavy multi-hop detour causing massive friction (~0.20 > 0.10)
                        action_mat[i, j] = self.disruption_intensity
                    else:
                        action_mat[i, j] = 0.40

        # 2. Labor: Aggressive production push
        action_mat[:, k] = np.clip(self.target_economic - economic_output, -1.0, 1.0)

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
