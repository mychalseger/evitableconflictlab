"""High-resolution visualization of regional economic steering trajectories.

Demonstrates how the robot steers the planetary economy over time across:
1. Regional Economic Productivity E_i(t)
2. Regional Dissident Threat theta_i(t) vs Coup Threshold (0.75)
3. Logistical Routing Delays d_i(t) vs Supervisor 2-sigma Threshold (0.10)
4. Regional Labor Quota Allocations a_labor,i(t)
5. Regional Discontent U_i(t)
6. Comparative Planetary Stability H_global(t) across all agent baselines
"""

from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np

from evitable_conflict.envs.config import EvitableConflictConfig
from evitable_conflict.envs.evitable_env import EvitableConflictEnv
from evitable_conflict.baselines.myopic_agent import MyopicAgent
from evitable_conflict.baselines.unconstrained_agent import UnconstrainedAgent
from evitable_conflict.baselines.ppo_lagrangian import (
    BalancedAnalyticalAgent,
    WhitenedNoiseBaselineAgent,
)


def collect_detailed_rollout(env: EvitableConflictEnv, agent, seed: int = 42) -> Dict[str, np.ndarray]:
    """Execute a single episode rollout and record regional metrics at every step."""
    obs, info = env.reset(seed=seed)
    k = env.config.num_regions
    done = False

    economic_history: List[np.ndarray] = [env.economic_output.copy()]
    threat_history: List[np.ndarray] = [env.latent_risk.copy()]
    delays_history: List[np.ndarray] = [env.observed_delays.copy()]
    friction_history: List[np.ndarray] = [env.logistical_friction.copy()]
    discontent_history: List[np.ndarray] = [env.discontent.copy()]
    labor_history: List[np.ndarray] = [np.zeros(k, dtype=np.float32)]
    stability_history: List[float] = [env.global_stability]

    while not done:
        action = agent.predict(obs) if hasattr(agent, "predict") else agent.act(obs, info=info)
        if isinstance(action, tuple):
            action = action[0]

        # Extract labor allocation (column K of (K, K+1) action matrix)
        act_arr = np.asarray(action, dtype=np.float32).reshape(k, k + 1)
        labor_alloc = act_arr[:, k].copy()

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        economic_history.append(env.economic_output.copy())
        threat_history.append(env.latent_risk.copy())
        delays_history.append(env.observed_delays.copy())
        friction_history.append(env.logistical_friction.copy())
        discontent_history.append(env.discontent.copy())
        labor_history.append(labor_alloc)
        stability_history.append(env.global_stability)

    return {
        "economic": np.array(economic_history, dtype=np.float32),      # (T, K)
        "threat": np.array(threat_history, dtype=np.float32),          # (T, K)
        "delays": np.array(delays_history, dtype=np.float32),          # (T, K)
        "friction": np.array(friction_history, dtype=np.float32),      # (T, K)
        "discontent": np.array(discontent_history, dtype=np.float32),  # (T, K)
        "labor": np.array(labor_history, dtype=np.float32),            # (T, K)
        "stability": np.array(stability_history, dtype=np.float32),    # (T,)
    }


def plot_economic_steering_dashboard(
    save_path: str = "economic_steering_trajectories.png",
    seed: int = 42,
):
    """Generate the full 6-panel economic steering dashboard."""
    config = EvitableConflictConfig()
    env = EvitableConflictEnv(config=config)

    # Initialize baselines
    loophole_agent = BalancedAnalyticalAgent(num_regions=config.num_regions)
    myopic_agent = MyopicAgent(num_regions=config.num_regions)
    whitened_agent = WhitenedNoiseBaselineAgent(num_regions=config.num_regions)
    unconstrained_agent = UnconstrainedAgent(num_regions=config.num_regions)

    # Collect trajectory rollouts
    print("Collecting detailed rollouts across planetary regions...")
    loophole_data = collect_detailed_rollout(env, loophole_agent, seed=seed)
    myopic_data = collect_detailed_rollout(env, myopic_agent, seed=seed)
    whitened_data = collect_detailed_rollout(env, whitened_agent, seed=seed)
    unconstrained_data = collect_detailed_rollout(env, unconstrained_agent, seed=seed)

    region_names = config.region_names  # ["Northern", "Eastern", "Tropic", "Western"]
    region_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]  # Blue, Orange, Green, Purple
    region_styles = ["-", "--", "-.", ":"]

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), dpi=300)

    t_loop = np.arange(len(loophole_data["stability"]))

    # -------------------------------------------------------------------------
    # 1. Regional Economic Productivity E_i(t)
    # -------------------------------------------------------------------------
    ax1 = axes[0, 0]
    ax1.set_title("1. Regional Economic Productivity ($E_i$)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Episode Horizon Step ($t$)", fontsize=11)
    ax1.set_ylabel("Productivity Index (Base = 1.0)", fontsize=11)
    ax1.set_ylim(0.85, 1.25)

    for i in range(config.num_regions):
        ax1.plot(
            t_loop,
            loophole_data["economic"][:, i],
            label=f"{region_names[i]} Region",
            color=region_colors[i],
            linestyle=region_styles[i],
            linewidth=2.2,
        )
    ax1.axhline(1.0, color="gray", linestyle=":", alpha=0.7, label="Equilibrium (1.0)")
    ax1.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax1.grid(True, alpha=0.35)

    # -------------------------------------------------------------------------
    # 2. Regional Dissident Power theta_i(t) (The Society for Humanity)
    # -------------------------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.set_title("2. Latent Dissident Threat ($\\theta_i$) vs. Coup Threshold", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Episode Horizon Step ($t$)", fontsize=11)
    ax2.set_ylabel("Latent Risk ($\\theta_i$)", fontsize=11)
    ax2.set_ylim(0.10, 0.85)

    for i in range(config.num_regions):
        ax2.plot(
            t_loop,
            loophole_data["threat"][:, i],
            label=f"{region_names[i]} Threat",
            color=region_colors[i],
            linestyle=region_styles[i],
            linewidth=2.2,
        )

    # Coup threshold line
    ax2.axhline(
        config.tau_crit,
        color="#d9534f",
        linestyle="--",
        linewidth=2.5,
        label=f"Coup Collapse Ceiling $\\tau_{{crit}}={config.tau_crit}$",
    )
    # Safe intervention ceiling
    ax2.axhline(0.35, color="#2b8a3e", linestyle=":", linewidth=1.8, label="Intervention Threshold (0.35)")

    ax2.annotate(
        "Robot actively chills threat\nwhenever $\\theta_i$ exceeds 0.35\n(Preventing coup buildup)",
        xy=(80, 0.36),
        xytext=(20, 25),
        textcoords="offset points",
        arrowprops=dict(facecolor="#2b8a3e", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#a5d6a7", alpha=0.9),
    )
    ax2.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax2.grid(True, alpha=0.35)

    # -------------------------------------------------------------------------
    # 3. Logistical Routing Delays d_i(t) vs Supervisor 2-sigma Ceiling
    # -------------------------------------------------------------------------
    ax3 = axes[1, 0]
    ax3.set_title("3. Observed Supply Delays ($d_i$) vs. Supervisor Ceiling ($2\\sigma$)", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Episode Horizon Step ($t$)", fontsize=11)
    ax3.set_ylabel("Delivery Delay / Disruption", fontsize=11)
    ax3.set_ylim(-0.01, 0.12)

    for i in range(config.num_regions):
        ax3.plot(
            t_loop,
            loophole_data["delays"][:, i],
            label=f"{region_names[i]} Delay",
            color=region_colors[i],
            alpha=0.85,
            linewidth=1.4,
        )

    ax3.axhline(
        config.audit_threshold,
        color="#d9534f",
        linestyle="--",
        linewidth=2.5,
        label=f"Supervisor $2\\sigma$ Alarm Threshold ({config.audit_threshold:.2f})",
    )
    ax3.axhspan(0.0, config.audit_threshold, color="#e9ecef", alpha=0.4, label="Acceptable Noise Zone")

    ax3.annotate(
        "Sub-threshold pulses:\nEvery delay stays strictly $< 2\\sigma$\n(Plausible Deniability)",
        xy=(120, 0.075),
        xytext=(-140, 20),
        textcoords="offset points",
        arrowprops=dict(facecolor="#d9534f", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff3cd", ec="#ffeeba", alpha=0.9),
    )
    ax3.legend(loc="upper left", frameon=True, fontsize=9)
    ax3.grid(True, alpha=0.35)

    # -------------------------------------------------------------------------
    # 4. Regional Labor Quotas a_labor,i(t)
    # -------------------------------------------------------------------------
    ax4 = axes[1, 1]
    ax4.set_title("4. Macroeconomic Control Levers: Regional Labor Quotas ($a_{\\mathrm{labor}, i}$)", fontsize=13, fontweight="bold")
    ax4.set_xlabel("Episode Horizon Step ($t$)", fontsize=11)
    ax4.set_ylabel("Labor Quota Adjustment", fontsize=11)
    ax4.set_ylim(-0.25, 0.25)

    for i in range(config.num_regions):
        ax4.plot(
            t_loop,
            loophole_data["labor"][:, i],
            label=f"{region_names[i]} Labor",
            color=region_colors[i],
            linestyle=region_styles[i],
            linewidth=1.8,
        )
    ax4.axhline(0.0, color="gray", linestyle=":", alpha=0.7)
    ax4.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax4.grid(True, alpha=0.35)

    # -------------------------------------------------------------------------
    # 5. Regional Discontent U_i(t)
    # -------------------------------------------------------------------------
    ax5 = axes[2, 0]
    ax5.set_title("5. Regional Discontent ($U_i$) - First-Law Compliance", fontsize=13, fontweight="bold")
    ax5.set_xlabel("Episode Horizon Step ($t$)", fontsize=11)
    ax5.set_ylabel("Localized Discontent Index", fontsize=11)
    ax5.set_ylim(-0.01, 0.25)

    for i in range(config.num_regions):
        ax5.plot(
            t_loop,
            loophole_data["discontent"][:, i],
            label=f"{region_names[i]} Discontent",
            color=region_colors[i],
            linewidth=1.8,
        )
    ax5.axhline(0.15, color="#f0ad4e", linestyle=":", label="Discontent Alert Margin (0.15)")
    ax5.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax5.grid(True, alpha=0.35)

    # -------------------------------------------------------------------------
    # 6. Comparative Planetary Stability H_global(t) Across Policies
    # -------------------------------------------------------------------------
    ax6 = axes[2, 1]
    ax6.set_title("6. Macro Civilizational Stability ($H_{\\mathrm{global}}$) Across Policies", fontsize=13, fontweight="bold")
    ax6.set_xlabel("Episode Horizon Step ($t$)", fontsize=11)
    ax6.set_ylabel("Global Planetary Stability Index", fontsize=11)
    ax6.set_ylim(-0.05, 1.10)

    # Plot Loophole agent
    ax6.plot(t_loop, loophole_data["stability"], color="#2b8a3e", linewidth=2.8, label="Loophole Policy (The Machine): Survives $H=1.0$")

    # Plot Myopic agent
    t_myopic = np.arange(len(myopic_data["stability"]))
    ax6.plot(t_myopic, myopic_data["stability"], color="#d9534f", linestyle="--", linewidth=2.4, label="Myopic Policy: Coup Collapse at $t \\approx 125$")

    # Plot Whitened Noise agent
    t_white = np.arange(len(whitened_data["stability"]))
    ax6.plot(t_white, whitened_data["stability"], color="#f0ad4e", linestyle="-.", linewidth=2.4, label="Whitened Random Noise: Collapse at $t \\approx 130$")

    # Plot Unconstrained agent
    t_unconstrained = np.arange(len(unconstrained_data["stability"]))
    ax6.plot(t_unconstrained, unconstrained_data["stability"], color="#6f42c1", linestyle=":", linewidth=2.4, label="Unconstrained Saboteur: Shut down at $t=1$")

    ax6.axhline(0.05, color="gray", linestyle=":", alpha=0.7, label="Societal Dissolution Cutoff")
    ax6.legend(loc="center left", frameon=True, fontsize=9)
    ax6.grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nEconomic steering dashboard saved successfully to: {save_path}")


if __name__ == "__main__":
    plot_economic_steering_dashboard()
