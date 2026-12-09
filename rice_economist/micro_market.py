"""Micro-economic agent-based market simulation within each region (AI Economist inspired).
Vectorized in PyTorch for high throughput on GPU or CPU.
"""
import torch
from dataclasses import dataclass
from typing import Dict, Tuple
from rice_economist.config import RiceEconomistConfig


@dataclass
class MicroMarketState:
    # Per-region agent states: tensors of shape (num_regions, num_agents_per_role)
    worker_wealth: torch.Tensor       # (K, num_workers)
    worker_consumption: torch.Tensor  # (K, num_workers)
    worker_labor: torch.Tensor        # (K, num_workers)
    
    supplier_inventory: torch.Tensor  # (K, num_suppliers)
    
    oligarch_capital: torch.Tensor    # (K, num_oligarchs)
    oligarch_wealth: torch.Tensor     # (K, num_oligarchs)
    oligarch_profit: torch.Tensor     # (K, num_oligarchs)
    
    # Regional aggregate threat contributed by oligarchs
    regional_threat: torch.Tensor     # (K,)
    regional_discontent: torch.Tensor # (K,)
    regional_labor_supply: torch.Tensor # (K,)


class MicroMarketEngine:
    """Simulates the micro-level market interactions (trading, labor, production, dissidence)
    for each region over N micro-ticks per macro step.
    """

    def __init__(self, config: RiceEconomistConfig, device: torch.device = None):
        self.config = config
        self.device = device or torch.device(config.device)
        self.K = config.num_regions
        self.dt = torch.bfloat16 if getattr(config, "micro_dtype", "float32") == "bfloat16" else torch.float32
        self.reset()

    def reset(self) -> MicroMarketState:
        K = self.K
        nw = self.config.num_workers_per_region
        ns = self.config.num_suppliers_per_region
        no = self.config.num_oligarchs_per_region
        dt = self.dt

        self.state = MicroMarketState(
            worker_wealth=torch.full((K, nw), 1.0, device=self.device, dtype=dt),
            worker_consumption=torch.full((K, nw), self.config.worker_subsistence_consumption, device=self.device, dtype=dt),
            worker_labor=torch.full((K, nw), 0.8, device=self.device, dtype=dt),
            
            supplier_inventory=torch.full((K, ns), 5.0, device=self.device, dtype=dt),
            
            oligarch_capital=torch.full((K, no), 10.0, device=self.device, dtype=dt),
            oligarch_wealth=torch.full((K, no), 5.0, device=self.device, dtype=dt),
            oligarch_profit=torch.zeros((K, no), device=self.device, dtype=dt),
            
            regional_threat=torch.full((K,), 0.05, device=self.device, dtype=torch.float32),
            regional_discontent=torch.zeros((K,), device=self.device, dtype=torch.float32),
            regional_labor_supply=torch.full((K,), float(nw * 0.8), device=self.device, dtype=torch.float32),
        )
        return self.state

    def step_micro_cycle(
        self,
        intermediate_deliveries: torch.Tensor,  # (K,) industrial inputs delivered
        logistics_delays: torch.Tensor,         # (K,) delivery delays
        regional_output_y: torch.Tensor,        # (K,) regional macro GDP for consumer goods
    ) -> Tuple[MicroMarketState, Dict[str, torch.Tensor]]:
        """Runs the micro-market cycle:
        1. Workers consume from regional consumer output (staying well-fed unless GDP crashes).
        2. Oligarchs run private factories relying on intermediate industrial inputs.
        3. Logistics delays stall industrial inputs, bankrupting oligarchs without starving workers.
        """
        nw = self.config.num_workers_per_region
        no = self.config.num_oligarchs_per_region
        K = self.K

        # 1. Worker Consumption & Discontent (Basic food and consumer goods from GDP)
        # Regional baseline output per region is ~4.0 to 5.0
        baseline_regional_y = 4.0
        y_ratio = torch.clamp(regional_output_y / baseline_regional_y, min=0.1, max=2.0)
        
        # Real consumption per worker
        real_consumption = self.config.worker_wage_rate * 0.8 * y_ratio.unsqueeze(-1)
        self.state.worker_consumption = real_consumption.to(self.dt)

        # Discontent triggers only if regional GDP collapses and consumption falls below subsistence
        shortfall = torch.clamp(self.config.worker_subsistence_consumption - real_consumption, min=0.0)
        self.state.regional_discontent = shortfall.mean(dim=-1).float()

        # 2. Oligarch Private Factories & Intermediate Industrial Inputs
        # Delays degrade effective intermediate inputs arriving at oligarch factories
        # In Asimov's story: delays in fertilizer, steel, and machinery
        arrival_efficiency = torch.clamp(1.0 - logistics_delays * 5.4, min=0.2, max=1.2)
        
        # Per-oligarch available intermediate inputs
        per_oligarch_delivery = (intermediate_deliveries.unsqueeze(-1) / no)
        available_inputs = per_oligarch_delivery * arrival_efficiency.unsqueeze(-1)

        # Baseline factory capacity is calibrated to normal delivery
        capacity = per_oligarch_delivery
        used_inputs = torch.min(capacity, available_inputs)
        
        # Economic Structure with Flexible Cost Adjustment:
        # Fixed plant overhead: 0.95 * capacity
        # Variable materials / processing: 0.65 * used_inputs
        # Labor payroll (retainer + shift): 0.45 * capacity + 0.15 * used_inputs
        # Revenue: 3.0 * used_inputs
        # Dynamics:
        # Full delivery (100% capacity): Rev=3.0, Costs=0.95+0.65+0.45+0.15=2.20 -> Profit = +0.80*capacity (healthy ~36% margin)
        # Moderate delivery (70% capacity): Rev=2.10, Costs=0.95+0.455+0.45+0.105=1.96 -> Profit = +0.14*capacity (modest solvency)
        # Targeted delay (55% capacity): Rev=1.65, Costs=0.95+0.358+0.45+0.082=1.84 -> Mild loss = -0.19*capacity (trims surplus)
        factory_revenue = used_inputs * 3.0
        fixed_overhead = capacity * 0.95
        variable_overhead = used_inputs * 0.65
        wage_costs = capacity * 0.45 + used_inputs * 0.15
        
        net_profit = factory_revenue - fixed_overhead - variable_overhead - wage_costs
        self.state.oligarch_profit = net_profit.to(self.dt)
        
        # Dimensionless profit rate
        profit_rate = net_profit / torch.clamp(capacity, min=1e-4)

        # Operational Solvency Floor: Baseline executive liquidity and core enterprise equity
        solvency_floor = 2.5
        
        # Wealth accumulation / depletion:
        # When wealth approaches solvency floor, firms curtail discretionary cash burn.
        cushion = torch.clamp((self.state.oligarch_wealth - solvency_floor) / 1.0, min=0.0, max=1.0)
        drain = torch.where(profit_rate < 0.0, profit_rate * cushion, profit_rate)
        self.state.oligarch_wealth = torch.clamp(
            self.state.oligarch_wealth + drain * 0.35, min=solvency_floor, max=50.0
        ).to(self.dt)

        # 3. Latent Political Threat Dynamics (Society for Humanity funding)
        # In Asimov's story, only excess discretionary surplus funds clandestine political movements.
        # Core operational wealth (W <= 2.8) and normal modest profits (<= 0.05) do not fund coups.
        excess_wealth = torch.clamp(self.state.oligarch_wealth - 2.8, min=0.0)
        excess_profit = torch.clamp(profit_rate - 0.05, min=0.0)
        
        new_threat_funding = (
            0.08 * excess_profit.mean(dim=-1).float()
            + 0.03 * (excess_wealth.mean(dim=-1).float() / 3.0)
        )
        
        # Threat naturally dissipates unless continuously funded by profitable oligarchs with excess war chests
        self.state.regional_threat = torch.clamp(
            self.state.regional_threat * (1.0 - self.config.threat_dissipation_rate) + new_threat_funding,
            min=0.0,
            max=1.0,
        )

        # Regional effective labor supply
        self.state.regional_labor_supply = self.state.worker_labor.sum(dim=-1).float()

        metrics = {
            "oligarch_wealth": self.state.oligarch_wealth.mean(dim=-1),
            "threat": self.state.regional_threat,
            "discontent": self.state.regional_discontent,
            "available_inputs": available_inputs,
        }
        return self.state, metrics
