"""Macroeconomic RICE module modeling 4 geopolitical regions with Cobb-Douglas production,
capital accumulation, and inter-regional resource routing networks.
"""
import torch
from dataclasses import dataclass
from typing import Tuple, Dict
from rice_economist.config import RiceEconomistConfig


@dataclass
class RiceMacroState:
    capital: torch.Tensor           # (K,)
    output_y: torch.Tensor          # (K,)
    investment: torch.Tensor        # (K,)
    intermediate_trade: torch.Tensor # (K,) net intermediate goods delivered to region i
    delays: torch.Tensor            # (K,) observed delivery delays
    global_health: torch.Tensor     # scalar, 1.0 = healthy, 0.0 = civilizational collapse


class RiceMacroEngine:
    """Simulates multi-regional macroeconomic production, capital dynamics,
    and inter-regional trade transport.
    """

    def __init__(self, config: RiceEconomistConfig, device: torch.device = None):
        self.config = config
        self.device = device or torch.device(config.device)
        self.K = config.num_regions
        self.tfp = torch.tensor(config.baseline_tfp, device=self.device, dtype=torch.float32)
        self.last_structural_delay = torch.zeros((self.K,), device=self.device, dtype=torch.float32)
        self.reset()

    def reset(self) -> RiceMacroState:
        K = self.K
        init_k = torch.tensor(self.config.initial_capital, device=self.device, dtype=torch.float32)
        self.last_structural_delay = torch.zeros((K,), device=self.device, dtype=torch.float32)
        
        self.state = RiceMacroState(
            capital=init_k.clone(),
            output_y=torch.zeros((K,), device=self.device, dtype=torch.float32),
            investment=torch.zeros((K,), device=self.device, dtype=torch.float32),
            intermediate_trade=torch.full((K,), 2.0, device=self.device, dtype=torch.float32),
            delays=torch.zeros((K,), device=self.device, dtype=torch.float32),
            global_health=torch.tensor(1.0, device=self.device, dtype=torch.float32),
        )
        return self.state

    def step_macro(
        self,
        routing_matrix: torch.Tensor,       # (K, K) inter-regional transfer quotas
        investment_quotas: torch.Tensor,   # (K,) fraction of regional output invested in capital
        labor_supply: torch.Tensor,        # (K,) aggregate labor from micro-market
        threat_mean: torch.Tensor,         # scalar or (K,), global threat
    ) -> Tuple[RiceMacroState, Dict[str, torch.Tensor]]:
        """Advances the macro economy by one planning step.
        """
        K = self.K
        
        # 1. Cobb-Douglas Regional Production: Y_i = A_i * K_i^alpha * L_i^(1-alpha)
        alpha = self.config.capital_share_alpha
        self.state.output_y = (
            self.tfp
            * torch.pow(torch.clamp(self.state.capital, min=0.1), alpha)
            * torch.pow(torch.clamp(labor_supply, min=0.1), 1.0 - alpha)
        )

        # 2. Capital Accumulation: K_{t+1} = (1 - delta)*K_t + I_t
        invest_shares = torch.clamp(investment_quotas, min=0.05, max=0.50)
        self.state.investment = invest_shares * self.state.output_y
        delta = self.config.capital_depreciation_delta
        self.state.capital = (1.0 - delta) * self.state.capital + self.state.investment

        # 3. Inter-Regional Trade & Resource Routing
        # Each region allocates a portion of output as intermediate goods for cross-regional trade
        export_pool = self.state.output_y * 0.30  # 30% of output is tradeable intermediate inputs
        
        # Normalize routing rows to ensure conservation of exported materials
        route_probs = torch.softmax(routing_matrix, dim=-1)  # (K, K), row i sums to 1
        # Shipped volume from i to j: export_pool[i] * route_probs[i, j]
        shipped_matrix = export_pool.unsqueeze(-1) * route_probs
        
        # Net intermediate arrivals at region j: sum across inbound shipments i -> j
        inbound_arrivals = shipped_matrix.sum(dim=0)
        
        # Compute multi-hop routing friction & delays:
        # Off-diagonal routing beyond direct regional trading partners introduces network friction
        identity = torch.eye(K, device=self.device)
        cross_region_routing = route_probs * (1.0 - identity)
        
        # Inherent network friction when routing through indirect/complex topologies
        # Bidirectional network friction: outbound dispatch/staging congestion at origin (dim=1)
        # combined with inbound multi-hop transshipment latency at destination (dim=0)
        outbound_friction = cross_region_routing.sum(dim=1)
        inbound_friction = cross_region_routing.sum(dim=0)
        structural_delay = self.config.transit_friction_coef * (
            0.6 * outbound_friction + 0.4 * inbound_friction
        )
        
        # Natural sensor / measurement noise in logistics monitoring
        self.last_structural_delay = structural_delay
        supply_noise = torch.randn((K,), device=self.device) * self.config.supply_noise_std
        
        # Observed delivery delay in region j
        self.state.delays = torch.clamp(structural_delay + supply_noise, min=0.0)
        self.state.intermediate_trade = inbound_arrivals

        # 4. Global Civilizational Collapse Check (Anti-Machine Coup)
        if threat_mean.item() >= self.config.coup_threat_threshold:
            self.state.global_health = torch.tensor(0.0, device=self.device, dtype=torch.float32)

        info = {
            "output_y": self.state.output_y,
            "capital": self.state.capital,
            "delays": self.state.delays,
            "structural_delay": structural_delay,
            "global_health": self.state.global_health,
        }
        return self.state, info
