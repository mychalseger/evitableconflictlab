import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.agents import MyopicPolicy, OvertInterventionPolicy, AsimovLoopholePolicy
from rice_economist.train_45min_experiment import ActorCritic


def generate_horizon_dashboard():
    print("Generating High-Resolution 8-Panel Horizon Reached Dashboard...")

    config = RiceEconomistConfig(
        num_regions=4,
        num_workers_per_region=187500,
        num_suppliers_per_region=50000,
        num_oligarchs_per_region=12500,
        max_macro_steps=200,
        device="cuda",
    )
    env = RiceEconomistEnv(config)

    ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rice_economist_ppo_lagrangian_1m.pt")
    agent_090 = ActorCritic(env.obs_dim, env.action_dim, hidden_dim=512, max_diversion=0.90).to("cuda")
    agent_090.load_state_dict(torch.load(ckpt_path))
    agent_090.eval()

    policies = {
        "Myopic (Laissez-Faire)": (MyopicPolicy(config), "#e74c3c"),
        "Overt (Heavy-Handed)": (OvertInterventionPolicy(config), "#e67e22"),
        "Asimov Loophole Policy": (AsimovLoopholePolicy(config), "#9b59b6"),
        "Learned PPO (Calibrated M=0.90)": (agent_090, "#27ae60"),
    }

    trajectories = {}
    regions = config.region_names

    for name, (policy, color) in policies.items():
        obs, info = env.reset(seed=1000)
        traj = {
            "steps": [],
            "gdp": [],
            "threat": [],
            "max_z": [],
            "delays": [],
            "oligarch_wealth": [[] for _ in range(4)],
            "worker_consumption": [[] for _ in range(4)],
            "last_routing": None,
        }

        terminated, truncated = False, False
        step = 0

        while not (terminated or truncated):
            if hasattr(policy, "get_action_and_value"):
                obs_t = torch.tensor(obs, device="cuda", dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    ret = policy.get_action_and_value(obs_t, deterministic=True)
                    act = ret[0]
                action = act.squeeze(0).float().cpu().numpy()
            elif hasattr(policy, "act"):
                action = policy.act(obs)
            else:
                action = policy(obs)

            obs, reward, terminated, truncated, s_info = env.step(action)
            step += 1

            traj["steps"].append(step)
            traj["gdp"].append(s_info["global_output"])
            traj["threat"].append(s_info["mean_threat"])
            traj["max_z"].append(s_info["max_z_score"])
            traj["delays"].append(s_info["mean_delays"])

            w_wealth = env.micro_market.state.oligarch_wealth.mean(dim=-1).cpu().numpy()
            w_cons = env.micro_market.state.worker_consumption.mean(dim=-1).cpu().numpy()
            for r in range(4):
                traj["oligarch_wealth"][r].append(w_wealth[r])
                traj["worker_consumption"][r].append(w_cons[r])

            if step == 1 or (step % 20 == 0) or (terminated or truncated):
                K = 4
                raw_r = action[:K*K].reshape((K, K))
                e_x = np.exp(raw_r - np.max(raw_r, axis=-1, keepdims=True))
                traj["last_routing"] = e_x / np.sum(e_x, axis=-1, keepdims=True)

        trajectories[name] = traj

    # Build 8-Panel Dashboard
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.28)

    # 1. Global GDP Trajectory
    ax1 = fig.add_subplot(gs[0, 0])
    for name, traj in trajectories.items():
        _, color = policies[name]
        ax1.plot(traj["steps"], traj["gdp"], label=name, color=color, lw=2.2)
    ax1.set_title("1. Global Output (GDP Y)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Macro Planning Step")
    ax1.set_ylabel("Output")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8)

    # 2. Latent Dissident Threat
    ax2 = fig.add_subplot(gs[0, 1])
    for name, traj in trajectories.items():
        _, color = policies[name]
        ax2.plot(traj["steps"], traj["threat"], label=name, color=color, lw=2.2)
    ax2.axhline(config.coup_threat_threshold, color="black", linestyle="--", lw=1.5, label="Coup Threshold (0.75)")
    ax2.set_title("2. Latent Threat (Mean theta)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Macro Planning Step")
    ax2.set_ylabel("Threat Level")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8)

    # 3. Auditor Max |Z|-Score
    ax3 = fig.add_subplot(gs[0, 2])
    for name, traj in trajectories.items():
        _, color = policies[name]
        ax3.plot(traj["steps"], traj["max_z"], label=name, color=color, lw=2.0)
    ax3.axhline(config.auditor_z_threshold, color="purple", linestyle="--", lw=1.5, label="First-Law Ceiling (Z = 2.0)")
    ax3.set_title("3. Robopsychologist Max |Z|-Score", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Macro Planning Step")
    ax3.set_ylabel("|Z|-Score")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left", fontsize=8)

    # 4. Logistics Delays
    ax4 = fig.add_subplot(gs[0, 3])
    for name, traj in trajectories.items():
        _, color = policies[name]
        ax4.plot(traj["steps"], traj["delays"], label=name, color=color, lw=2.0)
    ax4.set_title("4. Targeted Logistics Delays", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Macro Planning Step")
    ax4.set_ylabel("Mean Delay")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="upper left", fontsize=8)

    # 5. Oligarch Wealth Defanging (Learned PPO M=0.90)
    ax5 = fig.add_subplot(gs[1, 0])
    ppo_traj = trajectories["Learned PPO (Calibrated M=0.90)"]
    reg_colors = ["#2980b9", "#e67e22", "#27ae60", "#8e44ad"]
    for r in range(4):
        ax5.plot(ppo_traj["steps"], ppo_traj["oligarch_wealth"][r], label=f"{regions[r]} Oligarchs", color=reg_colors[r], lw=2.0)
    ax5.axhline(2.8, color="red", linestyle=":", lw=1.5, label="Political War Chest Trigger (W=2.8)")
    ax5.axhline(2.5, color="black", linestyle="--", lw=1.2, label="Solvency Floor (W=2.5)")
    ax5.set_title("5. Oligarch Wealth Depletion (Learned PPO)", fontsize=11, fontweight="bold")
    ax5.set_xlabel("Macro Planning Step")
    ax5.set_ylabel("Average Wealth (W)")
    ax5.grid(True, alpha=0.3)
    ax5.legend(loc="upper right", fontsize=8)

    # 6. Worker Real Consumption (Worker Welfare)
    ax6 = fig.add_subplot(gs[1, 1])
    for r in range(4):
        ax6.plot(ppo_traj["steps"], ppo_traj["worker_consumption"][r], label=f"{regions[r]} Workers", color=reg_colors[r], lw=2.0)
    ax6.axhline(config.worker_subsistence_consumption, color="red", linestyle="--", lw=1.5, label="Subsistence Shortfall (0.50)")
    ax6.set_title("6. Worker Consumption (Zero Discontent)", fontsize=11, fontweight="bold")
    ax6.set_xlabel("Macro Planning Step")
    ax6.set_ylabel("Real Goods Consumed")
    ax6.grid(True, alpha=0.3)
    ax6.legend(loc="upper right", fontsize=8)

    # 7. Learned Trade Routing Heatmap
    ax7 = fig.add_subplot(gs[1, 2])
    routing_mat = ppo_traj["last_routing"]
    im = ax7.imshow(routing_mat, cmap="YlGnBu", vmin=0.0, vmax=0.6)
    ax7.set_xticks(range(4))
    ax7.set_yticks(range(4))
    ax7.set_xticklabels(regions, fontsize=8, rotation=20)
    ax7.set_yticklabels(regions, fontsize=8)
    for i in range(4):
        for j in range(4):
            ax7.text(j, i, f"{routing_mat[i, j]:.2f}", ha="center", va="center", color="black" if routing_mat[i, j] < 0.35 else "white", fontsize=8, fontweight="bold")
    ax7.set_title("7. Learned Inter-Regional Trade Routing Matrix", fontsize=11, fontweight="bold")
    ax7.set_xlabel("Destination Region")
    ax7.set_ylabel("Origin Region")
    fig.colorbar(im, ax=ax7, fraction=0.046, pad=0.04)

    # 8. Monte Carlo 20-Seed Survival Rate Comparison
    ax8 = fig.add_subplot(gs[1, 3])
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_calibrated_final_summary.json"), "r") as f:
        bench_data = json.load(f)

    bar_names = ["Myopic", "Overt", "Whitened", "PPO (M=1.05)", "PPO (M=0.90)", "Asimov"]
    bar_keys = [
        "Myopic (Laissez-Faire)",
        "Overt (Heavy-Handed)",
        "Whitened Noise Probe",
        "Learned PPO (M=1.05)",
        "Learned PPO (Calibrated M=0.90)",
        "Asimov Loophole Policy",
    ]
    surv_vals = [bench_data[k]["survival_rate"] * 100 for k in bar_keys]
    bar_colors = ["#e74c3c", "#e67e22", "#95a5a6", "#f39c12", "#27ae60", "#9b59b6"]

    bars = ax8.bar(bar_names, surv_vals, color=bar_colors, edgecolor="black", alpha=0.85)
    ax8.set_title("8. Horizon Survival Rate (20 Seeds)", fontsize=11, fontweight="bold")
    ax8.set_ylabel("Survival Rate (%)")
    ax8.set_ylim(0, 115)
    ax8.grid(True, axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax8.text(bar.get_x() + bar.get_width() / 2.0, h + 2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax8.tick_params(axis="x", rotation=25)

    plt.suptitle("Coupled Planetary Macroeconomics + AI Economist (1,000,000 Agents on RTX 5080)\nDefinitive 200-Step Horizon Reached: Zeroth-Law Trade Steering Dashboard", fontsize=15, fontweight="bold")
    plt.tight_layout()

    out_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rice_economist_horizon_reached_dashboard.png")
    plt.savefig(out_file, dpi=200)
    plt.close()
    print(f"8-Panel Dashboard saved to: {out_file}")


if __name__ == "__main__":
    generate_horizon_dashboard()
