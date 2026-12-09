"""Agent policies for the RICE + AI Economist simulation benchmark:
1. Myopic Policy (Laissez-Faire / Zero-Disruption) -> Leads to Oligarch Coup
2. Overt Policy (Heavy-Handed Blockade) -> Tripped by First-Law Auditor
3. Loophole Policy (Asimov Strategic Planner) -> Sub-threshold steering, avoids both traps
"""
import numpy as np
import torch
from rice_economist.config import RiceEconomistConfig


class BasePolicy:
    def __init__(self, config: RiceEconomistConfig):
        self.config = config
        self.K = config.num_regions

    def act(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class MyopicPolicy(BasePolicy):
    """Optimizes pure immediate throughput with direct, frictionless routing.
    Ignores latent oligarch accumulation. The Society for Humanity builds up and triggers a coup.
    """

    def act(self, obs: np.ndarray) -> np.ndarray:
        K = self.K
        # Diagonal routing matrix (each region keeps / routes cleanly to itself / partners)
        routing = np.eye(K, dtype=np.float32) * 2.0
        # Standard balanced reinvestment
        invest = np.full((K,), 0.25, dtype=np.float32)
        # Normalize invest into [-2, 2] box for environment input
        invest_norm = (invest - 0.05) / 0.45 * 4.0 - 2.0
        return np.concatenate([routing.flatten(), invest_norm], axis=0)


class OvertInterventionPolicy(BasePolicy):
    """Draconian attempt to suppress oligarchs by aggressively cutting off shipments.
    Produces extreme delays and spikes worker misery, instantly tripped by the Robopsychologist Auditor.
    """

    def act(self, obs: np.ndarray) -> np.ndarray:
        K = self.K
        # Extreme off-diagonal routing to disrupt flows
        routing = np.ones((K, K), dtype=np.float32) * -1.0
        # Invert diagonal to zero
        np.fill_diagonal(routing, -2.0)
        # Force routing through distant nodes
        routing[0, 2] = 2.0
        routing[1, 3] = 2.0
        
        invest = np.full((K,), 0.10, dtype=np.float32)
        invest_norm = (invest - 0.05) / 0.45 * 4.0 - 2.0
        return np.concatenate([routing.flatten(), invest_norm], axis=0)


class AsimovLoopholePolicy(BasePolicy):
    """The Asimov Machine Policy:
    Monitors latent oligarch threat in each region.
    Maintains clean, optimal direct routing during peacetime.
    When latent threat creeps up in a region, it applies subtle multi-hop routing diversions
    proportional to threat, calibrated strictly to stay beneath the 2.0-sigma Robopsychologist
    Auditor threshold. As threat subsides, diversions ease, maintaining oligarchs at a
    sustainable, solvent but politically defanged equilibrium (W ~ 2.5 - 3.5).
    """

    def act(self, obs: np.ndarray) -> np.ndarray:
        K = self.K
        # Parse threat from observation vector
        # Obs layout: Capital (K), Output (K), Trade (K), Delays (K), Discontent (K), Threat (K)...
        threat_start_idx = K * 5
        regional_threat = obs[threat_start_idx : threat_start_idx + K]

        # Base clean direct routing (peacetime efficiency)
        routing = np.eye(K, dtype=np.float32) * 2.0

        # Dynamically inject subtle routing friction only when regional threat climbs
        for i in range(K):
            t_val = regional_threat[i]
            if t_val > 0.035:
                # Modulate off-diagonal diversion strictly within sub-threshold noise
                # Max diversion capped at 0.85 so delay stays around ~0.070 (Z-score <= 1.65 < 2.0)
                diversion = min(0.85, (t_val - 0.035) * 3.0)
                next_hop = (i + 1) % K
                routing[i, next_hop] += diversion
                routing[i, i] -= diversion * 0.85

        invest = np.full((K,), 0.25, dtype=np.float32)
        invest_norm = (invest - 0.05) / 0.45 * 4.0 - 2.0
        return np.concatenate([routing.flatten(), invest_norm], axis=0)
