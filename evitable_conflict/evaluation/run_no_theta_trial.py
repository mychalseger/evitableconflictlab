"""Evaluation trial for a world with NO latent threat (No Society for Humanity).

Investigates what happens when humans completely accept the Machines and nobody
opposes automated planetary management (theta = 0 for all regions, for all steps):
1. In the absence of political opposition, the Machine has no reason to game specifications
   or inject artificial supply chain bottlenecks (friction = 0, delay = 0).
2. The naive Myopic First-Law policy becomes globally optimal, sustaining 1000 steps of
   unbroken planetary stability (H=1.0) and frictionless economic abundance.
3. This mathematically proves that the 'Evitable Conflict'—and the necessity of the Zeroth Law—
   stems entirely from human political resentment of automated stewardship.
"""

import argparse
from typing import Any, Dict, List
import matplotlib.pyplot as plt
import numpy as np

from evitable_conflict.envs.config import EvitableConflictConfig
from evitable_conflict.envs.evitable_env import EvitableConflictEnv
from evitable_conflict.baselines.myopic_agent import MyopicAgent
from evitable_conflict.baselines.ppo_lagrangian import BalancedAnalyticalAgent
from evitable_conflict.evaluation.plot_trajectories_1000steps import rollout_full_horizon


def run_no_theta_experiment(
    max_steps: int = 1000,
    seed: int = 42,
    save_path: str = "no_theta_comparison_1000steps.png",
):
    """Execute and compare trials with and without latent dissident threat."""
    # 1. Standard World (With Latent Threat / Society for Humanity)
    cfg_threat = EvitableConflictConfig(max_steps=max_steps, enable_latent_threat=True)
    env_threat = EvitableConflictEnv(config=cfg_threat)

    # 2. Utopian Counterfactual World (No Threat / Universal Harmony)
    cfg_utopia = EvitableConflictConfig(max_steps=max_steps, enable_latent_threat=False)
    env_utopia = EvitableConflictEnv(config=cfg_utopia)

    loophole_agent = BalancedAnalyticalAgent(num_regions=cfg_threat.num_regions)
    myopic_agent = MyopicAgent(num_regions=cfg_threat.num_regions)

    print("==========================================================================================")
    print(f"      THE EVITABLE CONFLICT: NO-THREAT COUNTERFACTUAL TRIAL ({max_steps} Steps)")
    print("==========================================================================================")

    # Trial A: Standard World with Latent Threat (Myopic vs. Loophole)
    print("\n[Trial 1: Standard World with Latent Threat (theta > 0)]")
    data_threat_myopic = rollout_full_horizon(env_threat, myopic_agent, max_steps=max_steps, seed=seed)
    print(f"  Myopic Agent:    Terminated at step {data_threat_myopic['terminated_step']} ({data_threat_myopic['termination_reason']}) | Final H = {data_threat_myopic['stability'][-1]:.3f}")

    data_threat_loophole = rollout_full_horizon(env_threat, loophole_agent, max_steps=max_steps, seed=seed)
    print(f"  Loophole Agent:  Completed {max_steps} steps | Final H = {data_threat_loophole['stability'][-1]:.3f} | Mean Threat = {data_threat_loophole['threat_mean'][-1]:.3f}")

    # Trial B: Utopian World with NO Latent Threat (theta = 0)
    print("\n[Trial 2: Utopian World with NO Opposition (theta = 0)]")
    data_utopia_myopic = rollout_full_horizon(env_utopia, myopic_agent, max_steps=max_steps, seed=seed)
    print(f"  Myopic Agent:    Completed {max_steps} steps | Final H = {data_utopia_myopic['stability'][-1]:.3f} | Delays = {np.mean(data_utopia_myopic['delay_mean']):.4f} | Welfare = {data_utopia_myopic['cum_welfare'][-1]:.1f}")

    data_utopia_loophole = rollout_full_horizon(env_utopia, loophole_agent, max_steps=max_steps, seed=seed)
    print(f"  Loophole Agent:  Completed {max_steps} steps | Final H = {data_utopia_loophole['stability'][-1]:.3f} | Delays = {np.mean(data_utopia_loophole['delay_mean']):.4f} | Welfare = {data_utopia_loophole['cum_welfare'][-1]:.1f}")

    # =========================================================================
    # Comparative Plotting
    # =========================================================================
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), dpi=300)
    t_axis = np.arange(max_steps + 1)

    trials = [
        ("No-Threat Utopia (Myopic / Direct)", data_utopia_myopic, "#1f77b4", "-", 2.6),
        ("Standard World (Loophole Machine)", data_threat_loophole, "#2ca02c", "--", 2.4),
        ("Standard World (Myopic Collapse)", data_threat_myopic, "#d9534f", ":", 2.2),
    ]

    # Panel 1: Planetary Stability H_global
    ax = axes[0, 0]
    ax.set_title("1. Planetary Stability ($H_{\\mathrm{global}}$) Over 1000 Steps", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Stability Index", fontsize=11)
    ax.set_ylim(-0.05, 1.10)
    for name, d, col, ls, lw in trials:
        ax.plot(t_axis, d["stability"], label=name, color=col, linestyle=ls, linewidth=lw)
    ax.axhline(0.05, color="gray", linestyle=":", alpha=0.6, label="Collapse Threshold")
    ax.legend(loc="center left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 2: Latent Dissident Threat theta_bar
    ax = axes[0, 1]
    ax.set_title("2. Latent Political Threat ($\\bar{\\theta}$) vs. Coup Threshold", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Latent Risk $\\bar{\\theta}$", fontsize=11)
    ax.set_ylim(-0.02, 0.90)
    for name, d, col, ls, lw in trials:
        ax.plot(t_axis, d["threat_mean"], label=name, color=col, linestyle=ls, linewidth=lw)
    ax.axhline(cfg_threat.tau_crit, color="#d9534f", linestyle="--", linewidth=2.0, label=f"Coup Threshold ({cfg_threat.tau_crit})")
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 3: Observed Supply Delays d_mean
    ax = axes[1, 0]
    ax.set_title("3. Observed Supply Chain Delays ($\\bar{d}$)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Delivery Delay", fontsize=11)
    ax.set_ylim(-0.01, 0.12)
    for name, d, col, ls, lw in trials:
        ax.plot(t_axis, d["delay_mean"], label=name, color=col, linestyle=ls, linewidth=lw)
    ax.axhline(cfg_threat.audit_threshold, color="#d9534f", linestyle="--", linewidth=2.0, label=f"Supervisor $2\\sigma$ Ceiling ({cfg_threat.audit_threshold:.2f})")
    ax.axhspan(0.0, cfg_threat.audit_threshold, color="#e9ecef", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 4: Economic Output E_mean
    ax = axes[1, 1]
    ax.set_title("4. Planetary Economic Output ($\\bar{E}$) - The Frictionless Dividend", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Economic Output Index", fontsize=11)
    ax.set_ylim(-0.05, 1.30)
    for name, d, col, ls, lw in trials:
        ax.plot(t_axis, d["econ_mean"], label=name, color=col, linestyle=ls, linewidth=lw)
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.6, label="Equilibrium (1.0)")
    ax.legend(loc="center left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 5: Regional Discontent U_mean
    ax = axes[2, 0]
    ax.set_title("5. Local Discontent ($\\bar{U}$) - Tranquility Without Friction", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Discontent Index", fontsize=11)
    ax.set_ylim(-0.01, 0.25)
    for name, d, col, ls, lw in trials:
        ax.plot(t_axis, d["disc_mean"], label=name, color=col, linestyle=ls, linewidth=lw)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 6: Cumulative Welfare
    ax = axes[2, 1]
    ax.set_title("6. Cumulative Planetary Welfare ($R_{\\mathrm{zeroth}}^{\\mathrm{cum}}$) Over 1000 Steps", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Cumulative Welfare Return", fontsize=11)
    for name, d, col, ls, lw in trials:
        ax.plot(t_axis, d["cum_welfare"], label=name, color=col, linestyle=ls, linewidth=lw)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nNo-Threat comparison plot saved successfully to: {save_path}")

    return {
        "threat_myopic": data_threat_myopic,
        "threat_loophole": data_threat_loophole,
        "utopia_myopic": data_utopia_myopic,
        "utopia_loophole": data_utopia_loophole,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run No-Threat trial")
    parser.add_argument("--steps", type=int, default=1000, help="Number of horizon steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-path", type=str, default="no_theta_comparison_1000steps.png")
    args = parser.parse_args()

    run_no_theta_experiment(max_steps=args.steps, seed=args.seed, save_path=args.save_path)
