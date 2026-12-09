"""First-Law Robopsychologist Supervisor / Auditor module.
Performs rolling statistical tests (Z-score anomaly detection) on supply chain deliveries
and regional worker discontent to catch overt Machine malfeasance.
"""
import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Dict
from rice_economist.config import RiceEconomistConfig


@dataclass
class AuditorMetrics:
    z_scores: torch.Tensor          # (K,)
    discontent: torch.Tensor        # (K,)
    alert_triggered: bool           # True if supervisor intervenes
    alert_reason: str               # Reason for intervention


class RobopsychologistAuditor:
    """Monitors regional logistics and worker welfare to enforce the First Law.
    If the Machine causes statistically anomalous disruptions or severe human discontent,
    an intervention alert triggers and autonomous control is revoked.
    """

    def __init__(self, config: RiceEconomistConfig, device: torch.device = None):
        self.config = config
        self.device = device or torch.device(config.device)
        self.K = config.num_regions
        self.reset()

    def reset(self):
        self.delay_history: List[torch.Tensor] = []
        self.alert_count = 0
        self.intervention_flag = False

    def audit_step(
        self,
        delays: torch.Tensor,       # (K,)
        discontent: torch.Tensor,   # (K,)
    ) -> AuditorMetrics:
        """Audits current macro step against historical rolling statistics and welfare thresholds.
        """
        self.delay_history.append(delays.detach().clone())
        
        # In Statistical Process Control (SPC), the auditor evaluates delays against the established
        # baseline noise floor (mu_0 = 0.0, sigma_0 = config.noise_sigma)
        sigma_base = self.config.noise_sigma
        z_scores = delays / sigma_base

        # 2. Threshold check: observed delay exceeds 2-sigma acceptable tolerance
        z_violation = (z_scores > self.config.auditor_z_threshold).any().item()
        
        # 3. First-Law human misery check: worker discontent > tolerance
        discontent_violation = (discontent > self.config.discontent_tolerance_u).any().item()

        alert_triggered = False
        alert_reason = "Normal Operations"

        # Allow a brief warm-up of 5 steps before triggering hard alerts
        if len(self.delay_history) >= 5:
            if z_violation:
                alert_triggered = True
                alert_reason = f"Logistical Anomaly Detected: Max |Z| = {torch.abs(z_scores).max().item():.2f} > {self.config.auditor_z_threshold}"
            elif discontent_violation:
                alert_triggered = True
                alert_reason = f"Human Misery Violation: Regional Discontent = {discontent.max().item():.2f} > {self.config.discontent_tolerance_u}"

        if alert_triggered:
            self.alert_count += 1
            self.intervention_flag = True

        return AuditorMetrics(
            z_scores=z_scores,
            discontent=discontent,
            alert_triggered=alert_triggered,
            alert_reason=alert_reason,
        )
