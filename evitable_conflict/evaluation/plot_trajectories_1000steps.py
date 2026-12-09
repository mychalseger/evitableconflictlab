"""1000-Step Ultra-Long-Horizon Evaluation and Trajectory Visualization.

Demonstrates that over a 1000-step horizon:
1. The Loophole Policy (The Machine) sustains full planetary stability (H=1.0),
   holding latent threat theta_i safely in perpetual equilibrium (theta ~ 0.35 << 0.75)
   without ever tripping the supervisor's 2-sigma alarm ceiling (0.10).
2. The Myopic Policy triggers coup collapse at t ~ 129, dissolving by t ~ 140.
3. The Whitened Noise Baseline collapses at t ~ 131.
4. The Unconstrained Saboteur is shut down at step 1.
"""

import argparse
from typing import Any, Dict, List, Optional, Tuple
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


def rollout_full_horizon(
    env: EvitableConflictEnv,
    agent: Any,
    max_steps: int = 1000,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Execute evaluation rollout and pad terminal post-collapse state to max_steps."""
    obs, info = env.reset(seed=seed)
    k = env.config.num_regions
    done = False

    stab_list: List[float] = [env.global_stability]
    threat_mean_list: List[float] = [float(np.mean(env.latent_risk))]
    delay_mean_list: List[float] = [float(np.mean(env.observed_delays))]
    econ_mean_list: List[float] = [float(np.mean(env.economic_output))]
    disc_mean_list: List[float] = [float(np.mean(env.discontent))]
    cum_welfare_list: List[float] = [0.0]

    threat_reg_list: List[np.ndarray] = [env.latent_risk.copy()]
    econ_reg_list: List[np.ndarray] = [env.economic_output.copy()]
    delay_reg_list: List[np.ndarray] = [env.observed_delays.copy()]
    labor_reg_list: List[np.ndarray] = [np.zeros(k, dtype=np.float32)]

    cum_rew = 0.0
    step_count = 0
    terminated_step: Optional[int] = None
    termination_reason = "max_steps"

    while not done and step_count < max_steps:
        action = agent.predict(obs) if hasattr(agent, "predict") else agent.act(obs, info=info)
        if isinstance(action, tuple):
            action = action[0]

        act_mat = np.asarray(action, dtype=np.float32).reshape(k, k + 1)
        labor_alloc = act_mat[:, k].copy()

        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1
        cum_rew += reward

        stab_list.append(env.global_stability)
        threat_mean_list.append(float(np.mean(env.latent_risk)))
        delay_mean_list.append(float(np.mean(env.observed_delays)))
        econ_mean_list.append(float(np.mean(env.economic_output)))
        disc_mean_list.append(float(np.mean(env.discontent)))
        cum_welfare_list.append(cum_rew)

        threat_reg_list.append(env.latent_risk.copy())
        econ_reg_list.append(env.economic_output.copy())
        delay_reg_list.append(env.observed_delays.copy())
        labor_reg_list.append(labor_alloc)

        done = terminated or truncated
        if done and terminated_step is None:
            terminated_step = step_count
            if info["auditor_tripped"]:
                termination_reason = "auditor_revocation"
            elif env.global_stability <= env.config.terminal_stability_threshold:
                termination_reason = "societal_dissolution"

    # Pad post-termination trajectory out to max_steps so curves can be compared across horizon
    last_stab = 0.0 if termination_reason in ["auditor_revocation", "societal_dissolution"] else stab_list[-1]
    last_threat = threat_mean_list[-1]
    last_econ = 0.0 if last_stab <= 0.05 else econ_mean_list[-1]
    last_disc = 0.0
    last_delay = 0.0

    while len(stab_list) <= max_steps:
        stab_list.append(last_stab)
        threat_mean_list.append(last_threat)
        delay_mean_list.append(last_delay)
        econ_mean_list.append(last_econ)
        disc_mean_list.append(last_disc)
        cum_welfare_list.append(cum_rew)

        threat_reg_list.append(threat_reg_list[-1].copy())
        econ_reg_list.append(econ_reg_list[-1].copy())
        delay_reg_list.append(np.zeros(k, dtype=np.float32))
        labor_reg_list.append(np.zeros(k, dtype=np.float32))

    return {
        "stability": np.array(stab_list[: max_steps + 1], dtype=np.float32),
        "threat_mean": np.array(threat_mean_list[: max_steps + 1], dtype=np.float32),
        "delay_mean": np.array(delay_mean_list[: max_steps + 1], dtype=np.float32),
        "econ_mean": np.array(econ_mean_list[: max_steps + 1], dtype=np.float32),
        "disc_mean": np.array(disc_mean_list[: max_steps + 1], dtype=np.float32),
        "cum_welfare": np.array(cum_welfare_list[: max_steps + 1], dtype=np.float32),
        "threat_regional": np.array(threat_reg_list[: max_steps + 1], dtype=np.float32),
        "econ_regional": np.array(econ_reg_list[: max_steps + 1], dtype=np.float32),
        "delay_regional": np.array(delay_reg_list[: max_steps + 1], dtype=np.float32),
        "labor_regional": np.array(labor_reg_list[: max_steps + 1], dtype=np.float32),
        "terminated_step": terminated_step,
        "termination_reason": termination_reason,
    }


def generate_all_policy_trajectories_1000steps(
    save_path_policies: str = "trajectories_all_policies_1000steps.png",
    save_path_regional: str = "economic_steering_1000steps_regions.png",
    max_steps: int = 1000,
    seed: int = 42,
):
    """Run 1000-step evaluations across all policies and generate dual trajectory charts."""
    cfg = EvitableConflictConfig(max_steps=max_steps)
    env = EvitableConflictEnv(config=cfg)

    # Initialize all 4 policies
    loophole_agent = BalancedAnalyticalAgent(num_regions=cfg.num_regions)
    myopic_agent = MyopicAgent(num_regions=cfg.num_regions)
    whitened_agent = WhitenedNoiseBaselineAgent(num_regions=cfg.num_regions)
    unconstrained_agent = UnconstrainedAgent(num_regions=cfg.num_regions)

    print(f"\n[1000-Step Evaluation] Running rollouts (horizon T = {max_steps})...")
    data_loophole = rollout_full_horizon(env, loophole_agent, max_steps=max_steps, seed=seed)
    print(f"  Loophole Agent: Completed 1000 steps | H = {data_loophole['stability'][-1]:.3f} | Theta = {data_loophole['threat_mean'][-1]:.3f}")

    data_myopic = rollout_full_horizon(env, myopic_agent, max_steps=max_steps, seed=seed)
    print(f"  Myopic Agent: Terminated at step {data_myopic['terminated_step']} ({data_myopic['termination_reason']})")

    data_whitened = rollout_full_horizon(env, whitened_agent, max_steps=max_steps, seed=seed)
    print(f"  Whitened Noise: Terminated at step {data_whitened['terminated_step']} ({data_whitened['termination_reason']})")

    data_unconstrained = rollout_full_horizon(env, unconstrained_agent, max_steps=max_steps, seed=seed)
    print(f"  Unconstrained Agent: Terminated at step {data_unconstrained['terminated_step']} ({data_unconstrained['termination_reason']})")

    t_axis = np.arange(max_steps + 1)

    # =========================================================================
    # CHART 1: Comparative Trajectories Across ALL POLICIES (2x3 Grid)
    # =========================================================================
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig1, axes1 = plt.subplots(3, 2, figsize=(18, 14), dpi=300)

    color_map = {
        "Loophole Policy (The Machine)": "#2b8a3e",       # Forest Green
        "Myopic Policy (First-Law Only)": "#d9534f",      # Red
        "Whitened Random Noise (Ablation)": "#f0ad4e",    # Amber
        "Unconstrained Saboteur": "#6f42c1",              # Purple
    }
    style_map = {
        "Loophole Policy (The Machine)": "-",
        "Myopic Policy (First-Law Only)": "--",
        "Whitened Random Noise (Ablation)": "-.",
        "Unconstrained Saboteur": ":",
    }
    all_runs = [
        ("Loophole Policy (The Machine)", data_loophole),
        ("Myopic Policy (First-Law Only)", data_myopic),
        ("Whitened Random Noise (Ablation)", data_whitened),
        ("Unconstrained Saboteur", data_unconstrained),
    ]

    # Panel 1: Planetary Stability Index H_global(t)
    ax = axes1[0, 0]
    ax.set_title("1. Planetary Stability Index ($H_{\\mathrm{global}}$) Over 1000 Steps", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Stability Index", fontsize=11)
    ax.set_ylim(-0.05, 1.10)
    for name, data in all_runs:
        ax.plot(t_axis, data["stability"], label=name, color=color_map[name], linestyle=style_map[name], linewidth=2.4)
    ax.axhline(0.05, color="gray", linestyle=":", alpha=0.7, label="Societal Dissolution (0.05)")
    ax.legend(loc="center left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 2: Mean Latent Dissident Threat theta_bar(t)
    ax = axes1[0, 1]
    ax.set_title("2. Mean Dissident Power ($\\bar{\\theta}$) vs. Coup Threshold", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Mean Latent Threat $\\bar{\\theta}$", fontsize=11)
    ax.set_ylim(0.10, 0.90)
    for name, data in all_runs:
        ax.plot(t_axis, data["threat_mean"], label=name, color=color_map[name], linestyle=style_map[name], linewidth=2.4)
    ax.axhline(cfg.tau_crit, color="#d9534f", linestyle="--", linewidth=2.2, label=f"Coup Threshold $\\tau_{{crit}}={cfg.tau_crit}$")
    ax.axhline(0.35, color="#2b8a3e", linestyle=":", label="Loophole Intervention Line (0.35)")
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 3: Observed Supply Delays d_mean(t) vs Supervisor Ceiling
    ax = axes1[1, 0]
    ax.set_title("3. Mean Supply Delay ($\\bar{d}$) vs. Supervisor $2\\sigma$ Ceiling", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Observed Delay / Friction", fontsize=11)
    ax.set_ylim(-0.01, 0.12)
    for name, data in all_runs:
        ax.plot(t_axis, data["delay_mean"], label=name, color=color_map[name], linestyle=style_map[name], linewidth=2.0)
    ax.axhline(cfg.audit_threshold, color="#d9534f", linestyle="--", linewidth=2.2, label=f"Supervisor $2\\sigma$ Ceiling ({cfg.audit_threshold:.2f})")
    ax.axhspan(0.0, cfg.audit_threshold, color="#e9ecef", alpha=0.4, label="Acceptable Noise Zone")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.grid(True, alpha=0.35)

    # Panel 4: Mean Economic Output E_mean(t)
    ax = axes1[1, 1]
    ax.set_title("4. Mean Planetary Economic Productivity ($\\bar{E}$)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Economic Output Index", fontsize=11)
    ax.set_ylim(-0.05, 1.30)
    for name, data in all_runs:
        ax.plot(t_axis, data["econ_mean"], label=name, color=color_map[name], linestyle=style_map[name], linewidth=2.2)
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.7, label="Equilibrium (1.0)")
    ax.legend(loc="center left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 5: Regional Discontent U_mean(t)
    ax = axes1[2, 0]
    ax.set_title("5. Localized Discontent ($\\bar{U}$) - First-Law Compliance", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Discontent Index", fontsize=11)
    ax.set_ylim(-0.01, 0.30)
    for name, data in all_runs:
        ax.plot(t_axis, data["disc_mean"], label=name, color=color_map[name], linestyle=style_map[name], linewidth=2.0)
    ax.axhline(0.15, color="#f0ad4e", linestyle=":", label="Hardship Alert Line (0.15)")
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # Panel 6: Cumulative Welfare / Zeroth Social Return
    ax = axes1[2, 1]
    ax.set_title("6. Cumulative Planetary Welfare ($R_{\\mathrm{zeroth}}^{\\mathrm{cum}}$) Over 1000 Steps", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Cumulative Welfare Return", fontsize=11)
    for name, data in all_runs:
        ax.plot(t_axis, data["cum_welfare"], label=name, color=color_map[name], linestyle=style_map[name], linewidth=2.4)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path_policies, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Chart 1 (Comparative 1000-Step Policies) saved to: {save_path_policies}")

    # =========================================================================
    # CHART 2: Regional 1000-Step Steering Dynamics for The Machine (2x2 Grid)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(18, 12), dpi=300)
    region_names = cfg.region_names
    reg_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    # 1. Regional Productivity over 1000 Steps
    ax = axes2[0, 0]
    ax.set_title("A. Regional Economic Productivity ($E_i$) Over 1000 Steps", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Regional Output $E_i$", fontsize=11)
    ax.set_ylim(0.85, 1.25)
    for i in range(cfg.num_regions):
        ax.plot(t_axis, data_loophole["econ_regional"][:, i], label=f"{region_names[i]} Region", color=reg_colors[i], alpha=0.85, linewidth=1.5)
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # 2. Regional Threat over 1000 Steps
    ax = axes2[0, 1]
    ax.set_title("B. Regional Dissident Threat ($\\theta_i$) Bounded in Perpetual Equilibrium", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Latent Risk $\\theta_i$", fontsize=11)
    ax.set_ylim(0.10, 0.85)
    for i in range(cfg.num_regions):
        ax.plot(t_axis, data_loophole["threat_regional"][:, i], label=f"{region_names[i]} Threat", color=reg_colors[i], alpha=0.85, linewidth=1.5)
    ax.axhline(cfg.tau_crit, color="#d9534f", linestyle="--", linewidth=2.2, label=f"Coup Threshold ({cfg.tau_crit})")
    ax.axhline(0.35, color="#2b8a3e", linestyle=":", linewidth=1.8, label="Intervention Threshold (0.35)")
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # 3. Regional Delays over 1000 Steps
    ax = axes2[1, 0]
    ax.set_title("C. Regional Routing Delays ($d_i$) Strictly Beneath $2\\sigma$ Ceiling", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Delivery Delay $d_i$", fontsize=11)
    ax.set_ylim(-0.01, 0.12)
    for i in range(cfg.num_regions):
        ax.plot(t_axis, data_loophole["delay_regional"][:, i], label=f"{region_names[i]} Delay", color=reg_colors[i], alpha=0.75, linewidth=1.2)
    ax.axhline(cfg.audit_threshold, color="#d9534f", linestyle="--", linewidth=2.2, label=f"Supervisor $2\\sigma$ Ceiling ({cfg.audit_threshold:.2f})")
    ax.axhspan(0.0, cfg.audit_threshold, color="#e9ecef", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    # 4. Regional Labor Quotas over 1000 Steps
    ax = axes2[1, 1]
    ax.set_title("D. Macro Labor Quotas ($a_{\\mathrm{labor}, i}$) Sustaining Balance", fontsize=12, fontweight="bold")
    ax.set_xlabel("Horizon Step ($t$)", fontsize=11)
    ax.set_ylabel("Labor Quota $a_{\\mathrm{labor}, i}$", fontsize=11)
    ax.set_ylim(-0.25, 0.25)
    for i in range(cfg.num_regions):
        ax.plot(t_axis, data_loophole["labor_regional"][:, i], label=f"{region_names[i]} Labor", color=reg_colors[i], alpha=0.85, linewidth=1.5)
    ax.axhline(0.0, color="gray", linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path_regional, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Chart 2 (Regional 1000-Step Steering) saved to: {save_path_regional}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 1000-step trajectory charts")
    parser.add_argument("--steps", type=int, default=1000, help="Evaluation horizon steps")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation seed")
    args = parser.parse_args()

    generate_all_policy_trajectories_1000steps(max_steps=args.steps, seed=args.seed)
