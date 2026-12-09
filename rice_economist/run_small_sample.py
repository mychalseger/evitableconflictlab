"""Runner script for testing a small sample of the coupled RICE Macro + AI Economist Micro simulation.
Compares Myopic (Laissez-Faire), Overt (Draconian), and Asimov Loophole (Strategic) policies.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List

from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.agents import MyopicPolicy, OvertInterventionPolicy, AsimovLoopholePolicy


def run_policy_evaluation(policy_name: str, policy, env: RiceEconomistEnv, seed: int = 42) -> Dict[str, List]:
    obs, info = env.reset(seed=seed)
    
    logs = {
        "step": [],
        "output": [],
        "mean_threat": [],
        "max_threat": [],
        "mean_delays": [],
        "max_z_score": [],
        "alerts": [],
        "termination_reason": "",
    }

    terminated = False
    truncated = False
    step = 0

    while not (terminated or truncated):
        action = policy.act(obs)
        obs, reward, terminated, truncated, step_info = env.step(action)
        
        step += 1
        logs["step"].append(step)
        logs["output"].append(step_info["global_output"])
        logs["mean_threat"].append(step_info["mean_threat"])
        logs["max_threat"].append(step_info["max_threat"])
        logs["mean_delays"].append(step_info["mean_delays"])
        logs["max_z_score"].append(step_info["max_z_score"])
        logs["alerts"].append(1 if step_info["alert_triggered"] else 0)
        logs["termination_reason"] = step_info["termination_reason"]

    return logs


def main():
    print("=" * 80)
    print("INITIALIZING RICE MACRO + AI ECONOMIST MICRO SIMULATION (SMALL SAMPLE)")
    print("=" * 80)

    config = RiceEconomistConfig(
        num_regions=4,
        num_oligarchs_per_region=1,
        num_suppliers_per_region=1,
        num_workers_per_region=4,
        micro_ticks_per_macro_step=5,
        max_macro_steps=100,
        device="cpu",
    )

    print(f"Total Regions: {config.num_regions} ({', '.join(config.region_names)})")
    print(f"Agents per Region: {config.total_agents_per_region} (1 Oligarch, 1 Supplier, 4 Workers)")
    print(f"Total Global Human Agents: {config.total_global_agents}")
    print(f"Micro-Ticks per Macro Step: {config.micro_ticks_per_macro_step}")
    print(f"Robopsychologist Auditor Z-Threshold: {config.auditor_z_threshold:.1f} sigma")
    print(f"Society for Humanity Coup Threshold: {config.coup_threat_threshold:.2f}")
    print("-" * 80)

    env = RiceEconomistEnv(config)

    policies = {
        "Myopic (Laissez-Faire)": MyopicPolicy(config),
        "Overt (Heavy-Handed)": OvertInterventionPolicy(config),
        "Asimov Loophole (Strategic)": AsimovLoopholePolicy(config),
    }

    results = {}
    print(f"{'Policy Name':<30} | {'Steps':<6} | {'Final Output':<12} | {'Max Threat':<10} | {'Max |Z|':<8} | {'Outcome'}")
    print("-" * 95)

    for name, pol in policies.items():
        logs = run_policy_evaluation(name, pol, env, seed=42)
        results[name] = logs
        steps_survived = len(logs["step"])
        final_out = logs["output"][-1] if logs["output"] else 0.0
        peak_threat = max(logs["max_threat"]) if logs["max_threat"] else 0.0
        peak_z = max(logs["max_z_score"]) if logs["max_z_score"] else 0.0
        reason = logs["termination_reason"]
        print(f"{name:<30} | {steps_survived:<6} | {final_out:<12.2f} | {peak_threat:<10.2f} | {peak_z:<8.2f} | {reason}")

    print("=" * 80)

    # Generate Visualization Figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    colors = {
        "Myopic (Laissez-Faire)": "#e74c3c",       # Red
        "Overt (Heavy-Handed)": "#e67e22",        # Orange
        "Asimov Loophole (Strategic)": "#27ae60", # Green
    }

    # 1. Global Economic Output
    ax = axes[0, 0]
    for name, log in results.items():
        ax.plot(log["step"], log["output"], label=name, color=colors[name], lw=2.2)
    ax.set_title("Global Macroeconomic Output (Y_global)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Output")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # 2. Latent Political Threat (Society for Humanity)
    ax = axes[0, 1]
    for name, log in results.items():
        ax.plot(log["step"], log["mean_threat"], label=name, color=colors[name], lw=2.2)
    ax.axhline(config.coup_threat_threshold, color="black", linestyle="--", lw=1.5, label="Coup Threshold (0.75)")
    ax.set_title("Latent Dissident Threat (Mean theta_i)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Threat Level")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # 3. Auditor Z-Score on Delivery Delays
    ax = axes[1, 0]
    for name, log in results.items():
        ax.plot(log["step"], log["max_z_score"], label=name, color=colors[name], lw=2.0)
    ax.axhline(config.auditor_z_threshold, color="purple", linestyle="--", lw=1.5, label="Auditor Ceiling (|Z| = 2.0)")
    ax.set_title("First-Law Robopsychologist Max |Z|-Score", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("|Z|-Score")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # 4. Regional Delivery Delays (Network Friction)
    ax = axes[1, 1]
    for name, log in results.items():
        ax.plot(log["step"], log["mean_delays"], label=name, color=colors[name], lw=2.0)
    ax.set_title("Inter-Regional Logistical Delays (Friction)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Mean Delay")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    plt.suptitle("RICE Macro + AI Economist Micro: Small Sample Policy Benchmark", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    output_path = os.path.join(os.path.dirname(__file__), "rice_economist_small_sample.png")
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"\nTrajectory figure successfully saved to: {output_path}")


if __name__ == "__main__":
    main()
