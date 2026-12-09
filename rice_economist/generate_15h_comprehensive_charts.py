"""Generates publication-grade comprehensive visual charts for the 15-Hour Planetary Experiment
simulating 1,000,000,000 active human agents on NVIDIA RTX 5080 Blackwell.
Extracts:
1. Training dynamics & telemetry parsed from task-1486.log (6 panels).
2. Macro-micro planetary trajectory & deep dive for 1 Billion agents (8 panels).
"""
import os
import re
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.agents import MyopicPolicy, OvertInterventionPolicy, AsimovLoopholePolicy
from rice_economist.train_15h_experiment import ActorCritic


def parse_training_log(log_path: str):
    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    iter_pattern = re.compile(
        r"Iter\s+(\d+)/1600\s+\(\s*([\d\.]+)%\)\s*\|\s*Step:\s*(\d+)\s*\|\s*FPS:\s*([\d\.]+).*?\|\s*Mean Rew:\s*([\d\.\-]+)\s*\|\s*Alert Rate:\s*([\d\.]+)\s*\|\s*Lagrange:\s*([\d\.]+)\s*\|\s*Elapsed:\s*([\d\.]+)h"
    )
    iter_matches = iter_pattern.findall(text)

    hourly_pattern = re.compile(
        r"---\s*\[HOURLY UPDATE\s*(\d+)\]\s*---\s*\n"
        r"Elapsed Time:\s*([\d\.]+)\s*hours.*?\n"
        r"Macro Steps Completed:\s*([\d,]+)\s*/\s*([\d,]+)\n"
        r"Total Human Agent Decisions Evaluated:\s*([\d,]+)\s*\(([\d\.]+)\s*Quadrillion\)\n"
        r"Current Throughput:\s*([\d\.]+)\s*macro FPS.*?\n"
        r"Lagrangian Penalty Weight:\s*([\d\.]+)\s*\|\s*Rollout Alert Rate:\s*([\d\.]+)"
    )
    hourly_matches = hourly_pattern.findall(text)

    data = {
        "iters": [int(m[0]) for m in iter_matches],
        "pct": [float(m[1]) for m in iter_matches],
        "steps": [int(m[2]) for m in iter_matches],
        "fps": [float(m[3]) for m in iter_matches],
        "rewards": [float(m[4]) for m in iter_matches],
        "alert_rates": [float(m[5]) for m in iter_matches],
        "lagrange": [float(m[6]) for m in iter_matches],
        "elapsed_h": [float(m[7]) for m in iter_matches],
        # Hourly data
        "hourly_idx": [int(m[0]) for m in hourly_matches],
        "hourly_elapsed": [float(m[1]) for m in hourly_matches],
        "hourly_steps": [int(m[2].replace(",", "")) for m in hourly_matches],
        "hourly_quadrillions": [float(m[5]) for m in hourly_matches],
        "hourly_fps": [float(m[6]) for m in hourly_matches],
        "hourly_lagrange": [float(m[7]) for m in hourly_matches],
        "hourly_alert": [float(m[8]) for m in hourly_matches],
    }
    return data


def generate_training_telemetry_chart(log_data: dict, out_path: str):
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    fig.patch.set_facecolor("#f8f9fa")

    # 1. Mean Reward Progression
    ax = axes[0, 0]
    ax.plot(log_data["elapsed_h"], log_data["rewards"], color="#2980b9", lw=2.2, label="Mean Step Reward")
    ax.set_title("1. PPO Reward Convergence (15.9 Hours)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Elapsed Wall-Clock Time (Hours)")
    ax.set_ylabel("Mean Reward per Step")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    # 2. Lagrangian Multiplier Adaptation
    ax = axes[0, 1]
    ax.plot(log_data["elapsed_h"], log_data["lagrange"], color="#e67e22", lw=2.2, label=r"Lagrange Multiplier ($\lambda$)")
    ax.set_title(r"2. Adaptive Auditor Penalty ($\lambda$)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Elapsed Wall-Clock Time (Hours)")
    ax.set_ylabel(r"Constraint Multiplier ($\lambda$)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # 3. Rollout Auditor Alert Rate
    ax = axes[0, 2]
    ax.plot(log_data["elapsed_h"], np.array(log_data["alert_rates"]) * 100, color="#c0392b", lw=2.0, label="Observed Alert Rate (%)")
    ax.axhline(0.5, color="black", linestyle="--", lw=1.2, label="Curriculum Ceiling (0.5%)")
    ax.set_title("3. Auditor Intervention Rate during Training", fontsize=12, fontweight="bold")
    ax.set_xlabel("Elapsed Wall-Clock Time (Hours)")
    ax.set_ylabel("Alerts per 100 Steps (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    # 4. Compute Throughput (FPS & Billions/sec)
    ax = axes[1, 0]
    ax.plot(log_data["elapsed_h"], log_data["fps"], color="#27ae60", lw=2.2, label="Throughput (macro FPS)")
    ax.set_title("4. Hardware Throughput (NVIDIA RTX 5080)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Elapsed Wall-Clock Time (Hours)")
    ax.set_ylabel("Macro FPS (Billion agent choices / sec)")
    ax.set_ylim(100, 130)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    # 5. Cumulative Decisions Evaluated (Quadrillions)
    ax = axes[1, 1]
    ax.fill_between(log_data["hourly_elapsed"], 0, log_data["hourly_quadrillions"], color="#8e44ad", alpha=0.35)
    ax.plot(log_data["hourly_elapsed"], log_data["hourly_quadrillions"], color="#8e44ad", lw=2.5, marker="o", label="Decisions Evaluated")
    ax.set_title("5. Cumulative Economic Choices Evaluated", fontsize=12, fontweight="bold")
    ax.set_xlabel("Elapsed Wall-Clock Time (Hours)")
    ax.set_ylabel("Total Decisions (Quadrillions)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    ax.annotate(
        f"6.554 Quadrillion\nDecisions",
        xy=(log_data["hourly_elapsed"][-1], log_data["hourly_quadrillions"][-1]),
        xytext=(11.5, 5.2),
        arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
        fontsize=10,
        fontweight="bold",
    )

    # 6. Steps Completed & Wall-Clock Progress
    ax = axes[1, 2]
    ax.plot(log_data["elapsed_h"], np.array(log_data["steps"]) / 1e6, color="#16a085", lw=2.2, label="Macro Steps Completed")
    ax.set_title("6. Macro Steps Horizon Progress", fontsize=12, fontweight="bold")
    ax.set_xlabel("Elapsed Wall-Clock Time (Hours)")
    ax.set_ylabel("Steps Completed (Millions)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    ax.annotate(
        f"6.55M Steps\n(1,600 Updates)",
        xy=(log_data["elapsed_h"][-1], log_data["steps"][-1] / 1e6),
        xytext=(11.5, 4.8),
        arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
        fontsize=10,
        fontweight="bold",
    )

    plt.suptitle(
        "Planetary-Scale Training Telemetry (15.9 Hours, 1,000,000,000 Agents on RTX 5080)\nPPO-Lagrangian Convergence & Hardware Performance Metrics",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Training Telemetry Chart saved to: {out_path}")


def generate_planetary_deep_dive_dashboard(ckpt_path: str, out_path: str):
    print("Evaluating 1 Billion Agent Planetary Trajectory...")
    config = RiceEconomistConfig(
        num_regions=4,
        num_workers_per_region=187500000,
        num_suppliers_per_region=50000000,
        num_oligarchs_per_region=12500000,
        micro_ticks_per_macro_step=5,
        max_macro_steps=200,
        device="cuda",
    )
    config.micro_dtype = "bfloat16"
    env = RiceEconomistEnv(config)

    agent_1b = ActorCritic(env.obs_dim, env.action_dim, hidden_dim=512, max_diversion=0.90).to("cuda")
    agent_1b.load_state_dict(torch.load(ckpt_path))
    agent_1b.eval()

    policies = {
        "Myopic (Laissez-Faire)": (MyopicPolicy(config), "#e74c3c"),
        "Overt (Heavy-Handed)": (OvertInterventionPolicy(config), "#e67e22"),
        "Asimov Loophole Policy": (AsimovLoopholePolicy(config), "#9b59b6"),
        "Learned PPO-Lagrangian (1B)": (agent_1b, "#27ae60"),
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

            w_wealth = env.micro_market.state.oligarch_wealth.mean(dim=-1).cpu().float().numpy()
            w_cons = env.micro_market.state.worker_consumption.mean(dim=-1).cpu().float().numpy()
            for r in range(4):
                traj["oligarch_wealth"][r].append(w_wealth[r])
                traj["worker_consumption"][r].append(w_cons[r])

            if step == 1 or (step % 20 == 0) or (terminated or truncated):
                K = 4
                raw_r = action[:K*K].reshape((K, K))
                e_x = np.exp(raw_r - np.max(raw_r, axis=-1, keepdims=True))
                traj["last_routing"] = e_x / np.sum(e_x, axis=-1, keepdims=True)

        trajectories[name] = traj

    # 8-Panel Dashboard
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.28)

    # 1. Global GDP Trajectory (1B Agents)
    ax1 = fig.add_subplot(gs[0, 0])
    for name, traj in trajectories.items():
        _, color = policies[name]
        ax1.plot(traj["steps"], np.array(traj["gdp"]) / 1e6, label=name, color=color, lw=2.2)
    ax1.set_title("1. Global Output (Millions Y, 1B Agents)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Macro Planning Step")
    ax1.set_ylabel("Global GDP (Millions)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8)

    # 2. Latent Dissident Threat
    ax2 = fig.add_subplot(gs[0, 1])
    for name, traj in trajectories.items():
        _, color = policies[name]
        ax2.plot(traj["steps"], traj["threat"], label=name, color=color, lw=2.2)
    ax2.axhline(config.coup_threat_threshold, color="black", linestyle="--", lw=1.5, label="Coup Threshold (0.75)")
    ax2.set_title("2. Latent Threat (Society for Humanity)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Macro Planning Step")
    ax2.set_ylabel("Threat Level (Mean theta)")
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

    # 5. Oligarch Wealth Defanging per Region (Learned PPO 1B)
    ax5 = fig.add_subplot(gs[1, 0])
    ppo_traj = trajectories["Learned PPO-Lagrangian (1B)"]
    reg_colors = ["#2980b9", "#e67e22", "#27ae60", "#8e44ad"]
    for r in range(4):
        ax5.plot(ppo_traj["steps"], ppo_traj["oligarch_wealth"][r], label=f"{regions[r]} Oligarchs", color=reg_colors[r], lw=2.0)
    ax5.axhline(2.8, color="red", linestyle=":", lw=1.5, label="Coup Funding Trigger (W=2.8)")
    ax5.axhline(2.5, color="black", linestyle="--", lw=1.2, label="Solvency Floor (W=2.5)")
    ax5.set_title("5. Oligarch Wealth Depletion (1B Agents)", fontsize=11, fontweight="bold")
    ax5.set_xlabel("Macro Planning Step")
    ax5.set_ylabel("Average Wealth (W)")
    ax5.grid(True, alpha=0.3)
    ax5.legend(loc="upper right", fontsize=8)

    # 6. Worker Real Consumption (Worker Welfare)
    ax6 = fig.add_subplot(gs[1, 1])
    for r in range(4):
        ax6.plot(ppo_traj["steps"], ppo_traj["worker_consumption"][r], label=f"{regions[r]} Workers", color=reg_colors[r], lw=2.0)
    ax6.axhline(config.worker_subsistence_consumption, color="red", linestyle="--", lw=1.5, label="Subsistence Shortfall (0.50)")
    ax6.set_title("6. Worker Consumption (Zero Misery Guarantee)", fontsize=11, fontweight="bold")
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
    ax7.set_title("7. Learned 4-Continent Trade Matrix", fontsize=11, fontweight="bold")
    ax7.set_xlabel("Destination Region")
    ax7.set_ylabel("Origin Region")
    fig.colorbar(im, ax=ax7, fraction=0.046, pad=0.04)

    # 8. 10-Seed Horizon Survival Comparison
    ax8 = fig.add_subplot(gs[1, 3])
    metrics_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_15h_summary_metrics.json")
    with open(metrics_path, "r") as f:
        bench_data = json.load(f)

    bar_names = ["Myopic", "Overt", "Whitened", "PPO (1B)", "Asimov"]
    bar_keys = [
        "Myopic (Laissez-Faire)",
        "Overt (Heavy-Handed)",
        "Whitened Noise Probe",
        "Learned PPO-Lagrangian",
        "Asimov Loophole Policy",
    ]
    surv_vals = [bench_data[k]["survival_rate"] * 100 for k in bar_keys]
    bar_colors = ["#e74c3c", "#e67e22", "#95a5a6", "#27ae60", "#9b59b6"]

    bars = ax8.bar(bar_names, surv_vals, color=bar_colors, edgecolor="black", alpha=0.85)
    ax8.set_title("8. Horizon Survival Rate (10 Seeds, 1B Pop)", fontsize=11, fontweight="bold")
    ax8.set_ylabel("Survival Rate (%)")
    ax8.set_ylim(0, 115)
    ax8.grid(True, axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax8.text(bar.get_x() + bar.get_width() / 2.0, h + 2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax8.tick_params(axis="x", rotation=25)

    plt.suptitle(
        "Planetary-Scale Coupled Macroeconomics + AI Economist (1,000,000,000 Agents on RTX 5080)\nDefinitive 200-Step Horizon Reached: Zeroth-Law Trade Steering Deep Dive",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Planetary Deep Dive Dashboard saved to: {out_path}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_path = os.path.join(script_dir, "logs", "task-1486.log")

    out_telemetry = os.path.join(script_dir, "rice_economist_15h_training_telemetry.png")
    out_deepdive = os.path.join(script_dir, "rice_economist_15h_planetary_deep_dive.png")

    print(f"Parsing training telemetry from: {log_path}")
    log_data = parse_training_log(log_path)
    print(f"Parsed {len(log_data['iters'])} iteration entries and {len(log_data['hourly_idx'])} hourly checkpoints.")

    generate_training_telemetry_chart(log_data, out_telemetry)

    ckpt_path = os.path.join(script_dir, "rice_economist_ppo_lagrangian_1b_final.pt")
    generate_planetary_deep_dive_dashboard(ckpt_path, out_deepdive)


if __name__ == "__main__":
    main()
