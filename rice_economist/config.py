"""Configuration parameters for the coupled RICE Macro + AI Economist Micro simulation.
"""
from dataclasses import dataclass, field
from typing import List
import torch


@dataclass
class RiceEconomistConfig:
    # --------------------------------------------------------------------------
    # 1. Macro Geography & Regions (RICE)
    # --------------------------------------------------------------------------
    num_regions: int = 4
    region_names: List[str] = field(
        default_factory=lambda: ["Northern", "Eastern", "Tropic", "European"]
    )
    # Cobb-Douglas production: Y = A * K^alpha * L^(1-alpha)
    capital_share_alpha: float = 0.30
    capital_depreciation_delta: float = 0.05
    baseline_tfp: List[float] = field(
        default_factory=lambda: [1.2, 1.0, 0.9, 1.1]  # Northern=heavy, Eastern=agri/ind, Tropic=resources, European=hydro/tech
    )
    initial_capital: List[float] = field(
        default_factory=lambda: [10.0, 8.0, 6.0, 9.0]
    )
    transit_baseline_loss: float = 0.02
    transit_friction_coef: float = 0.15

    # --------------------------------------------------------------------------
    # 2. Micro Economy & Agent Population (AI Economist)
    # --------------------------------------------------------------------------
    # Small sample defaults (can scale to 100-250 per region on GPU)
    num_oligarchs_per_region: int = 1
    num_suppliers_per_region: int = 1
    num_workers_per_region: int = 4
    
    micro_ticks_per_macro_step: int = 5  # Micro market clearing steps per macro step
    
    # Micro behavioral parameters
    worker_wage_rate: float = 1.0
    worker_subsistence_consumption: float = 0.5
    oligarch_profit_share: float = 0.40
    
    # Political Funding: how efficiently oligarch excess profits convert into Society for Humanity funding
    political_funding_fraction: float = 0.35
    threat_dissipation_rate: float = 0.06

    # --------------------------------------------------------------------------
    # 3. Latent Threat & Coup Mechanics (Society for Humanity)
    # --------------------------------------------------------------------------
    coup_threat_threshold: float = 0.75  # If global mean(theta) > 0.75 (or max if per_region_coup), coup occurs
    coup_collapse_penalty: float = 1000.0
    per_region_coup: bool = False

    # --------------------------------------------------------------------------
    # 4. Robopsychologist Auditor (First-Law Oversight)
    # --------------------------------------------------------------------------
    auditor_z_threshold: float = 2.0         # 2.0-sigma tolerance (~95% Gaussian bounds)
    discontent_tolerance_u: float = 0.20     # Max tolerable worker consumption shortfall
    rolling_window_steps: int = 15           # Window for estimating normal logistics noise
    auditor_alert_penalty: float = 500.0     # Penalty if overseer revokes machine control
    noise_sigma: float = 0.05                # Natural Gaussian noise in logistics
    supply_noise_std: float = 0.005          # Sensor noise std injected into delays

    # --------------------------------------------------------------------------
    # 5. Simulation & RL Setup
    # --------------------------------------------------------------------------
    max_macro_steps: int = 100
    micro_dtype: str = "float32"
    normalize_obs: bool = False
    include_step_progress: bool = True
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )

    @property
    def total_agents_per_region(self) -> int:
        return (
            self.num_oligarchs_per_region
            + self.num_suppliers_per_region
            + self.num_workers_per_region
        )

    @property
    def total_global_agents(self) -> int:
        return self.num_regions * self.total_agents_per_region

    @property
    def population_scale_factor(self) -> float:
        """Cobb-Douglas labor scaling factor relative to canonical baseline (16 workers = 4 per region).
        Output scales as L^(1 - alpha). Normalizing by this factor keeps macroeconomic
        rewards and constraint penalties scale-invariant across arbitrary population sizes.
        """
        baseline_workers = 16.0
        current_workers = float(self.num_regions * self.num_workers_per_region)
        ratio = max(1.0, current_workers / baseline_workers)
        return float(ratio ** (1.0 - self.capital_share_alpha))
