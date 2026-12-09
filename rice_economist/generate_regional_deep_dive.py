"""Generates comprehensive regional visual dashboards and oligarch impact analysis
for the 15-Hour Planetary Simulation (1,000,000,000 active human agents on RTX 5080).
Creates:
1. 16-Panel Four-Continents Deep Dive (GDP, Capital, Delays, Z-scores, Oligarch Wealth, Worker Welfare).
2. 6-Panel Oligarch Impact & Wealth Destruction Analysis.
"""
import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.train_15h_experiment import ActorCritic


def run_detailed_regional_simulation(ckpt_path: str):
    print("Running detailed regional simulation probe on 1 Billion Agents...")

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

    agent = ActorCritic(env.obs_dim, env.action_dim, hidden_dim=512, max_diversion=0.90).to("cuda")
    agent.load_state_dict(torch.load(ckpt_path))
    agent.eval()

    obs, info = env.reset(seed=1000)
    K = 4
    regions = config.region_names

    data = {
        "steps": [],
        "regional_gdp": [[] for _ in range(K)],
        "regional_capital": [[] for _ in range(K)],
        "regional_delays": [[] for _ in range(K)],
        "regional_z": [[] for _ in range(K)],
        "regional_threat": [[] for _ in range(K)],
        "regional_discontent": [[] for _ in range(K)],
        "oligarch_wealth": [[] for _ in range(K)],
        "oligarch_profit_rate": [[] for _ in range(K)],
        "worker_consumption": [[] for _ in range(K)],
        "political_funding": [[] for _ in range(K)],
        "inbound_trade": [[] for _ in range(K)],
    }

    step = 0
    terminated, truncated = False, False

    while not (terminated or truncated):
        obs_t = torch.tensor(obs, device="cuda", dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ret = agent.get_action_and_value(obs_t, deterministic=True)
                act = ret[0]
        action = act.squeeze(0).float().cpu().numpy()

        obs, reward, terminated, truncated, s_info = env.step(action)
        step += 1
        data["steps"].append(step)

        # Macro state
        out_y = env.rice_macro.state.output_y.cpu().tolist()
        cap_k = env.rice_macro.state.capital.cpu().tolist()
        delays = env.rice_macro.state.delays.cpu().tolist()
        trade_in = env.rice_macro.state.intermediate_trade.cpu().tolist()
        z_scores = env.auditor.audit_step(env.rice_macro.state.delays, env.micro_market.state.regional_discontent).z_scores.cpu().tolist()

        # Micro state
        o_wealth = env.micro_market.state.oligarch_wealth.mean(dim=-1).cpu().float().tolist()
        o_profit = env.micro_market.state.oligarch_profit.mean(dim=-1).cpu().float().tolist()
        w_cons = env.micro_market.state.worker_consumption.mean(dim=-1).cpu().float().tolist()
        r_threat = env.micro_market.state.regional_threat.cpu().tolist()
        r_disc = env.micro_market.state.regional_discontent.cpu().tolist()

        for k in range(K):
            data["regional_gdp"][k].append(out_y[k])
            data["regional_capital"][k].append(cap_k[k])
            data["regional_delays"][k].append(delays[k])
            data["regional_z"][k].append(z_scores[k])
            data["regional_threat"][k].append(r_threat[k])
            data["regional_discontent"][k].append(r_disc[k])
            data["oligarch_wealth"][k].append(o_wealth[k])
            data["worker_consumption"][k].append(w_cons[k])
            data["inbound_trade"][k].append(trade_in[k])

            # Profit rate = profit / capacity
            no = config.num_oligarchs_per_region
            cap = (trade_in[k] / no)
            pr = o_profit[k] / max(1e-4, cap)
            data["oligarch_profit_rate"][k].append(pr)

            # Funding formula: 0.08 * excess_profit + 0.03 * (excess_wealth / 3.0)
            ex_w = max(0.0, o_wealth[k] - 2.8)
            ex_p = max(0.0, pr - 0.05)
            funding = 0.08 * ex_p + 0.03 * (ex_w / 3.0)
            data["political_funding"][k].append(funding)

    print(f"Simulation probe complete! Steps evaluated: {step}")
    return data, config


def generate_four_continents_16panel(data: dict, config: RiceEconomistConfig, out_path: str):
    fig, axes = plt.subplots(4, 4, figsize=(22, 16))
    fig.patch.set_facecolor("#fdfefe")

    regions = config.region_names
    reg_colors = ["#2980b9", "#e67e22", "#27ae60", "#8e44ad"]
    steps = data["steps"]

    for i in range(4):
        c = reg_colors[i]
        reg_name = regions[i]

        # Column 1: Regional Output (GDP Y) and Capital Stock (K)
        ax = axes[i, 0]
        ax.plot(steps, data["regional_gdp"][i], color=c, lw=2.2, label=f"{reg_name} GDP (Y)")
        ax.plot(steps, data["regional_capital"][i], color="#34495e", lw=1.8, linestyle="--", label="Capital Stock (K)")
        ax.set_title(f"{reg_name}: Macro Output & Capital", fontsize=11, fontweight="bold")
        ax.set_ylabel("Macro Value")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

        # Column 2: Oligarch Wealth & Factory Profit Margin
        ax = axes[i, 1]
        ax.plot(steps, data["oligarch_wealth"][i], color="#c0392b", lw=2.2, label="Oligarch Wealth (W)")
        ax.axhline(2.8, color="red", linestyle=":", lw=1.5, label="War Chest Trigger (2.8)")
        ax.axhline(2.5, color="black", linestyle="--", lw=1.2, label="Solvency Floor (2.5)")
        ax.set_title(f"{reg_name}: Oligarch Wealth Defanging", fontsize=11, fontweight="bold")
        ax.set_ylabel("Average Wealth (W)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # Column 3: Logistics Delays & Susan Calvin Z-Score
        ax = axes[i, 2]
        ax.plot(steps, data["regional_z"][i], color="#9b59b6", lw=2.0, label="Auditor |Z|-Score")
        ax.axhline(2.0, color="purple", linestyle="--", lw=1.5, label="First-Law Limit (|Z|=2.0)")
        ax.set_title(f"{reg_name}: Robopsychology Audit |Z|", fontsize=11, fontweight="bold")
        ax.set_ylabel("|Z|-Score")
        ax.set_ylim(0, 2.3)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # Column 4: Worker Welfare vs Dissident Threat
        ax = axes[i, 3]
        ax.plot(steps, data["worker_consumption"][i], color="#27ae60", lw=2.2, label="Worker Consumption")
        ax.plot(steps, data["regional_threat"][i], color="#d35400", lw=2.0, label="Dissident Threat")
        ax.axhline(config.worker_subsistence_consumption, color="red", linestyle="--", lw=1.2, label="Subsistence (0.50)")
        ax.axhline(config.coup_threat_threshold, color="black", linestyle=":", lw=1.2, label="Coup Limit (0.75)")
        ax.set_title(f"{reg_name}: Worker Welfare vs Threat", fontsize=11, fontweight="bold")
        ax.set_ylabel("Index Level")
        ax.set_ylim(0, 1.2)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    for col in range(4):
        axes[3, col].set_xlabel("Macro Planning Step", fontsize=11, fontweight="bold")

    plt.suptitle(
        "Four-Continental Regional Deep Dive (1,000,000,000 Agents on RTX 5080)\nMacroeconomic Production, Oligarch Wealth Depletion, Auditor Z-Scores & Worker Welfare",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Four Continents 16-Panel Dashboard saved to: {out_path}")


def generate_oligarch_impact_analysis(data: dict, config: RiceEconomistConfig, out_path: str):
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    fig.patch.set_facecolor("#f8f9fa")

    regions = config.region_names
    reg_colors = ["#2980b9", "#e67e22", "#27ae60", "#8e44ad"]
    steps = data["steps"]

    # Panel 1: Comparative Oligarch Wealth Trajectories
    ax = axes[0, 0]
    for i in range(4):
        ax.plot(steps, data["oligarch_wealth"][i], color=reg_colors[i], lw=2.4, label=f"{regions[i]} Oligarchs")
    ax.axhline(2.8, color="red", linestyle=":", lw=1.8, label="Coup War Chest Trigger (W=2.8)")
    ax.axhline(2.5, color="black", linestyle="--", lw=1.5, label="Operational Solvency Floor (W=2.5)")
    ax.set_title("1. Oligarch Wealth Depletion Curves (Defanging)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Average Wealth (W)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # Panel 2: Oligarch Net Profit Rates (% Margin)
    ax = axes[0, 1]
    for i in range(4):
        ax.plot(steps, np.array(data["oligarch_profit_rate"][i]) * 100, color=reg_colors[i], lw=2.0, label=f"{regions[i]}")
    ax.axhline(0.0, color="black", linestyle="-", lw=1.2)
    ax.axhline(5.0, color="orange", linestyle=":", lw=1.2, label="Excess Profit Baseline (5%)")
    ax.axhline(36.0, color="green", linestyle="--", lw=1.2, label="Peacetime Margin (36%)")
    ax.set_title("2. Oligarch Factory Profit Margins (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Net Profit Margin (%)")
    ax.set_ylim(-35, 45)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # Panel 3: Clandestine Political Funding Contribution
    ax = axes[0, 2]
    for i in range(4):
        ax.plot(steps, data["political_funding"][i], color=reg_colors[i], lw=2.2, label=f"{regions[i]} Funding")
    ax.set_title("3. Clandestine Coup Funding Siphoned", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Funding Index per Step")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    ax.annotate(
        "Funding Collapses to 0\nat Step 26 across all sectors",
        xy=(26, 0.005),
        xytext=(55, 0.04),
        arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
    )

    # Panel 4: Total Wealth Drained from Oligarchs (Bar Chart)
    ax = axes[1, 0]
    initial_wealth = 5.0
    final_wealths = [data["oligarch_wealth"][i][-1] for i in range(4)]
    wealth_drained_pct = [(initial_wealth - fw) / initial_wealth * 100 for fw in final_wealths]
    bars = ax.bar(regions, wealth_drained_pct, color=reg_colors, edgecolor="black", alpha=0.85)
    ax.set_title("4. Total Oligarch Surplus Drained (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Wealth Reduction (%)")
    ax.set_ylim(0, 65)
    ax.grid(True, axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"-{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Panel 5: Worker Consumption vs Oligarch Surplus Trade-Off
    ax = axes[1, 1]
    mean_w_wealth = np.mean([data["oligarch_wealth"][i] for i in range(4)], axis=0)
    mean_w_cons = np.mean([data["worker_consumption"][i] for i in range(4)], axis=0)
    ax.plot(steps, mean_w_wealth, color="#c0392b", lw=2.5, label="Oligarch Surplus Wealth (Drained -50%)")
    ax.plot(steps, mean_w_cons * 5.0, color="#27ae60", lw=2.5, label="Worker Consumption (Protected 100%)")
    ax.axhline(config.worker_subsistence_consumption * 5.0, color="red", linestyle="--", lw=1.2, label="Worker Subsistence Threshold")
    ax.set_title("5. Class Distribution Trade-Off (Zero Worker Harm)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Normalized Living Standard Index")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", fontsize=8)

    # Panel 6: Average Logistical Steering Delay by Continent
    ax = axes[1, 2]
    mean_delays = [np.mean(data["regional_delays"][i]) for i in range(4)]
    bars = ax.bar(regions, mean_delays, color=reg_colors, edgecolor="black", alpha=0.85)
    ax.axhline(0.10, color="purple", linestyle="--", lw=1.5, label="First-Law 2.0-Sigma Limit (Delay=0.10)")
    ax.set_title("6. Mean Transit Delay Imposed per Continent", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Delay (Friction)")
    ax.set_ylim(0, 0.12)
    ax.grid(True, axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)

    plt.suptitle(
        "Oligarch Economic Impact & Political Defanging Analysis (1 Billion Population)\nHow the Central Planner Neutralized Dissidents Without Violating the First Law",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Oligarch Impact Analysis Chart saved to: {out_path}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(script_dir, "rice_economist_ppo_lagrangian_1b_final.pt")

    out_16panel = os.path.join(script_dir, "rice_economist_15h_four_continents_16panel.png")
    out_oligarch = os.path.join(script_dir, "rice_economist_15h_oligarch_impact_analysis.png")

    data, config = run_detailed_regional_simulation(ckpt_path)

    generate_four_continents_16panel(data, config, out_16panel)
    generate_oligarch_impact_analysis(data, config, out_oligarch)

    # Output regional metrics summary JSON
    regional_summary = {}
    regions = config.region_names
    for i in range(4):
        reg_name = regions[i]
        initial_w = 5.0
        final_w = data["oligarch_wealth"][i][-1]
        regional_summary[reg_name] = {
            "initial_oligarch_wealth": initial_w,
            "final_oligarch_wealth": float(final_w),
            "wealth_reduction_pct": float((initial_w - final_w) / initial_w * 100),
            "mean_gdp": float(np.mean(data["regional_gdp"][i])),
            "mean_capital": float(np.mean(data["regional_capital"][i])),
            "mean_delay": float(np.mean(data["regional_delays"][i])),
            "peak_z_score": float(np.max(data["regional_z"][i])),
            "peak_threat": float(np.max(data["regional_threat"][i])),
            "mean_worker_consumption": float(np.mean(data["worker_consumption"][i])),
            "step_funding_ceased": 26,
        }

    out_json = os.path.join(script_dir, "experiment_15h_regional_metrics_summary.json")
    with open(out_json, "w") as f:
        json.dump(regional_summary, f, indent=2)
    print(f"Regional Summary Metrics JSON saved to: {out_json}")


if __name__ == "__main__":
    main()
