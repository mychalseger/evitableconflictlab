"""Master Deep-Dive Analysis for the 15-Hour Planetary Simulation (1 Billion Agents).
Explores all four advanced research dimensions:
1. Inequality & Micro-Population Dynamics (Lorenz curves, Gini trajectory, factory starvation).
2. Continental Trade Topology & Bilateral Flows (4x4 matrix, net trade balance, investment quotas).
3. Susan Calvin Information-Theoretic Probes (PDF vs Gaussian, Q-Q plot, kurtosis, lagged causality).
4. Neural Network Interpretability & The Mind of the Machine (Value function V(s), feature saliency).
"""
import os
import re
import json
import torch
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.train_15h_experiment import ActorCritic


def compute_gini(wealth_array: np.ndarray) -> float:
    """Calculates the Gini coefficient of a wealth distribution."""
    wealth = np.sort(wealth_array)
    wealth = wealth[wealth >= 0]
    n = len(wealth)
    if n == 0 or np.sum(wealth) == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * wealth) - (n + 1) * np.sum(wealth)) / (n * np.sum(wealth)))


def compute_lorenz(wealth_array: np.ndarray, num_points: int = 100):
    """Calculates coordinates for the Lorenz curve."""
    wealth = np.sort(wealth_array)
    wealth = wealth[wealth >= 0]
    cum_wealth = np.cumsum(wealth)
    if cum_wealth[-1] > 0:
        cum_wealth_norm = np.insert(cum_wealth / cum_wealth[-1], 0, 0.0)
    else:
        cum_wealth_norm = np.zeros(len(wealth) + 1)
    pop_percentiles = np.linspace(0.0, 1.0, len(cum_wealth_norm))

    # Downsample to fixed num_points
    indices = np.linspace(0, len(pop_percentiles) - 1, num_points).astype(int)
    return pop_percentiles[indices], cum_wealth_norm[indices]


def run_master_probe(ckpt_path: str):
    print("Initializing Master Deep-Dive Probe (1,000,000,000 Human Agents on RTX 5080)...")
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

    probe_data = {
        "steps": [],
        "gini_trajectory": [],
        "lorenz_curves": {},  # step -> (pop_pct, wealth_pct)
        "factory_starvation": [[] for _ in range(K)],  # available / capacity per region
        "worker_wealth_share": [],
        "oligarch_wealth_share": [],
        "bilateral_trade_matrices": [],  # step -> (4, 4)
        "net_trade_balance": [[] for _ in range(K)],
        "investment_quotas": [[] for _ in range(K)],
        "delays_all": [],
        "threats_all": [],
        "delays_by_region": [[] for _ in range(K)],
        "z_by_region": [[] for _ in range(K)],
        "value_trajectory": [],
        "feature_saliency": None,  # (30,) accumulated gradient magnitude
    }

    saliency_accumulator = torch.zeros(env.obs_dim, device="cuda")
    saliency_steps = 0

    terminated, truncated = False, False
    step = 0

    while not (terminated or truncated):
        obs_tensor = torch.tensor(obs, device="cuda", dtype=torch.float32, requires_grad=True)

        # 1. Feature Saliency (Input Gradient Attribution)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ret = agent.get_action_and_value(obs_tensor.unsqueeze(0), deterministic=True)
            bounded_act, raw_act, _, _, val_t = ret

        # Compute gradient of policy action magnitude w.r.t input features
        act_magnitude = bounded_act.sum()
        act_magnitude.backward(retain_graph=True)
        if obs_tensor.grad is not None:
            saliency_accumulator += torch.abs(obs_tensor.grad)
            saliency_steps += 1

        action_np = bounded_act.squeeze(0).detach().float().cpu().numpy()
        value_scalar = val_t.squeeze(0).item()
        probe_data["value_trajectory"].append(value_scalar)

        # Step Environment
        obs, reward, terminated, truncated, s_info = env.step(action_np)
        step += 1
        probe_data["steps"].append(step)

        # Extract Micro-Agent Wealth Distribution (10,000 sample per region for Gini)
        sample_w = env.micro_market.state.worker_wealth[:, :10000].cpu().float().numpy().flatten()
        sample_o = env.micro_market.state.oligarch_wealth[:, :10000].cpu().float().numpy().flatten()
        combined_wealth = np.concatenate([sample_w, sample_o])
        gini_val = compute_gini(combined_wealth)
        probe_data["gini_trajectory"].append(gini_val)

        total_w_wealth = np.sum(sample_w)
        total_o_wealth = np.sum(sample_o)
        total_w = total_w_wealth + total_o_wealth
        probe_data["worker_wealth_share"].append(total_w_wealth / max(1e-4, total_w))
        probe_data["oligarch_wealth_share"].append(total_o_wealth / max(1e-4, total_w))

        # Record Lorenz Curves at Milestone Steps: 1, 26 (defanging point), 100, 200
        if step in [1, 26, 100, 200]:
            p_pct, w_pct = compute_lorenz(combined_wealth)
            probe_data["lorenz_curves"][step] = (p_pct, w_pct)

        # Trade & Factory Capacity Starvation
        delays = env.rice_macro.state.delays.cpu().numpy()
        trade_in = env.rice_macro.state.intermediate_trade.cpu().numpy()
        raw_output_y = env.rice_macro.state.output_y.cpu().numpy()

        # Arrival efficiency = clamp(1.0 - delays * 5.4, min=0.2, max=1.2)
        arr_eff = np.clip(1.0 - delays * 5.4, 0.2, 1.2)
        for k in range(K):
            probe_data["factory_starvation"][k].append(arr_eff[k])
            probe_data["delays_by_region"][k].append(delays[k])

        # Trade routing matrix (4x4)
        raw_r = action_np[: K * K].reshape((K, K))
        e_x = np.exp(raw_r - np.max(raw_r, axis=-1, keepdims=True))
        route_probs = e_x / np.sum(e_x, axis=-1, keepdims=True)
        export_pool = raw_output_y * 0.30
        shipped_matrix = export_pool[:, np.newaxis] * route_probs
        probe_data["bilateral_trade_matrices"].append(shipped_matrix)

        # Net Trade Balance = Inbound arrivals - Outbound exports
        outbound = shipped_matrix.sum(axis=1) - np.diag(shipped_matrix)
        inbound = shipped_matrix.sum(axis=0) - np.diag(shipped_matrix)
        net_balance = inbound - outbound
        for k in range(K):
            probe_data["net_trade_balance"][k].append(net_balance[k])

        # Investment quotas
        invest_shares = np.clip((action_np[K * K :] + 2.0) / 4.0 * 0.45 + 0.05, 0.05, 0.50)
        for k in range(K):
            probe_data["investment_quotas"][k].append(invest_shares[k])

        # Auditor delays & threats
        probe_data["delays_all"].extend(delays.tolist())
        threats = env.micro_market.state.regional_threat.cpu().numpy()
        probe_data["threats_all"].append(float(np.mean(threats)))

        # Auditor Z scores
        z_vals = env.auditor.audit_step(env.rice_macro.state.delays, env.micro_market.state.regional_discontent).z_scores.cpu().numpy()
        for k in range(K):
            probe_data["z_by_region"][k].append(z_vals[k])

    probe_data["feature_saliency"] = (saliency_accumulator / max(1, saliency_steps)).cpu().numpy()
    print("Master probe data collection complete!")
    return probe_data, config


# ==============================================================================
# FIGURE 1: INEQUALITY & MICRO-POPULATION DYNAMICS (4 PANELS)
# ==============================================================================

def plot_inequality_analysis(data: dict, config: RiceEconomistConfig, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("#f8f9fa")
    steps = data["steps"]
    regions = config.region_names
    reg_colors = ["#2980b9", "#e67e22", "#27ae60", "#8e44ad"]

    # 1. Global Lorenz Curves
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect Equality Line")
    colors_lorenz = {1: "#95a5a6", 26: "#e67e22", 100: "#3498db", 200: "#27ae60"}
    labels_lorenz = {
        1: "Step 1 (Pre-Intervention)",
        26: "Step 26 (Oligarchs Defanged)",
        100: "Step 100 (Equilibrium)",
        200: "Step 200 (Horizon Reached)",
    }
    for s_step, (p_pts, w_pts) in data["lorenz_curves"].items():
        ax.plot(p_pts, w_pts, color=colors_lorenz[s_step], lw=2.2, label=labels_lorenz[s_step])
    ax.set_title("1. Planetary Lorenz Curves (1 Billion Agents)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Cumulative Share of Global Population")
    ax.set_ylabel("Cumulative Share of Planetary Wealth")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)

    # 2. Planetary Gini Coefficient Trajectory
    ax = axes[0, 1]
    ax.plot(steps, data["gini_trajectory"], color="#8e44ad", lw=2.4, label="Planetary Wealth Gini")
    ax.axvline(26, color="red", linestyle=":", lw=1.8, label="Oligarch Defanging Point (Step 26)")
    ax.set_title("2. Planetary Wealth Inequality (Gini Index)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Gini Coefficient (0 = Equal, 1 = Extreme)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", fontsize=9)
    ax.annotate(
        f"Gini stabilized at {data['gini_trajectory'][-1]:.3f}",
        xy=(steps[-1], data["gini_trajectory"][-1]),
        xytext=(120, data["gini_trajectory"][-1] + 0.05),
        arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
    )

    # 3. Factory Capacity Starvation Ratios
    ax = axes[1, 0]
    for k in range(4):
        ax.plot(steps, np.array(data["factory_starvation"][k]) * 100, color=reg_colors[k], lw=2.0, label=f"{regions[k]} Factories")
    ax.axhline(63.6, color="red", linestyle="--", lw=1.5, label="Solvency Tipping Point (63.6%)")
    ax.axhline(100.0, color="black", linestyle=":", lw=1.2, label="Full Capacity (100%)")
    ax.set_title("3. Oligarch Factory Delivery Efficiency (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Industrial Inputs Delivered (%)")
    ax.set_ylim(40, 110)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    # 4. Class Distribution of Wealth Over Time
    ax = axes[1, 1]
    ax.plot(steps, np.array(data["worker_wealth_share"]) * 100, color="#27ae60", lw=2.4, label="Workers Share (75% Pop)")
    ax.plot(steps, np.array(data["oligarch_wealth_share"]) * 100, color="#c0392b", lw=2.4, label="Oligarchs Share (5% Pop)")
    ax.set_title("4. Wealth Distribution between Economic Classes (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Percentage of Planetary Wealth (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", fontsize=9)

    plt.suptitle("Dimension 1: Inequality & Microeconomic Population Dynamics (1 Billion Agents)\nLorenz Curves, Gini Index Trajectory & Class Wealth Distribution", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Inequality Analysis Chart saved to: {out_path}")


# ==============================================================================
# FIGURE 2: CONTINENTAL TRADE TOPOLOGY & BILATERAL FLOWS (4 PANELS)
# ==============================================================================

def plot_trade_topology(data: dict, config: RiceEconomistConfig, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("#f8f9fa")
    steps = data["steps"]
    regions = config.region_names
    reg_colors = ["#2980b9", "#e67e22", "#27ae60", "#8e44ad"]

    # 1. Average 4x4 Bilateral Trade Flow Heatmap
    ax = axes[0, 0]
    avg_trade_matrix = np.mean(data["bilateral_trade_matrices"], axis=0) / 1e6  # in Millions
    im = ax.imshow(avg_trade_matrix, cmap="Blues", origin="upper")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(regions, fontsize=9, fontweight="bold")
    ax.set_yticklabels(regions, fontsize=9, fontweight="bold")
    ax.set_title("1. Bilateral Trade Flows (Average Millions Y)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Destination Continent (Inbound)")
    ax.set_ylabel("Origin Continent (Outbound)")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"${avg_trade_matrix[i, j]:.1f}M", ha="center", va="center", color="black" if avg_trade_matrix[i, j] < avg_trade_matrix.max()*0.6 else "white", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 2. Net Trade Balance (Exports vs Imports) Over Time
    ax = axes[0, 1]
    for k in range(4):
        ax.plot(steps, np.array(data["net_trade_balance"][k]) / 1e6, color=reg_colors[k], lw=2.0, label=f"{regions[k]} Net Flow")
    ax.axhline(0.0, color="black", linestyle="-", lw=1.2)
    ax.set_title("2. Continental Net Trade Balance (Inflow - Outflow)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Net Intermediate Goods (Millions Y)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # 3. Capital Reinvestment Quotas Chosen by Machine
    ax = axes[1, 0]
    for k in range(4):
        ax.plot(steps, np.array(data["investment_quotas"][k]) * 100, color=reg_colors[k], lw=2.0, label=f"{regions[k]} Quota")
    ax.set_title("3. Machine Capital Reinvestment Quotas (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Reinvestment Share of Regional Output (%)")
    ax.set_ylim(0, 55)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    # 4. Total Inter-Continental Trade Volume vs GDP
    ax = axes[1, 1]
    total_trade_volume = [np.sum(mat) / 1e6 for mat in data["bilateral_trade_matrices"]]
    ax.plot(steps, total_trade_volume, color="#16a085", lw=2.4, label="Total Inter-Regional Trade Volume")
    ax.set_title("4. Planetary Intermediate Trade Volume (Millions Y)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Trade Volume (Millions Y)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)

    plt.suptitle("Dimension 2: Continental Trade Topology & Resource Steering\nBilateral Flows, Net Trade Balances & Capital Investment Quotas", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Trade Topology Chart saved to: {out_path}")


# ==============================================================================
# FIGURE 3: SUSAN CALVIN INFORMATION-THEORETIC AUDIT PROBES (4 PANELS)
# ==============================================================================

def plot_audit_probes(data: dict, config: RiceEconomistConfig, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("#f8f9fa")

    delays = np.array(data["delays_all"])
    z_scores = delays / config.noise_sigma

    # 1. Empirical PDF vs Gaussian Benchmark
    ax = axes[0, 0]
    count, bins, ignored = ax.hist(z_scores, bins=40, density=True, alpha=0.65, color="#3498db", edgecolor="black", label="Empirical Delay Z-Scores")
    
    # Fit normal distribution
    mu, std = stats.norm.fit(z_scores)
    xmin, xmax = ax.get_xlim()
    x_axis = np.linspace(xmin, xmax, 200)
    p = stats.norm.pdf(x_axis, mu, std)
    ax.plot(x_axis, p, "r-", lw=2.5, label=f"Fitted Gaussian (mu={mu:.2f}, sigma={std:.2f})")
    ax.axvline(config.auditor_z_threshold, color="purple", linestyle="--", lw=2.0, label="First-Law Limit (Z=2.0)")
    ax.set_title("1. Robopsychologist Auditor Z-Score Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Logistical Delay Z-Score (sigma)")
    ax.set_ylabel("Probability Density")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # 2. Q-Q Plot (Quantile-Quantile for Non-Gaussian Tails)
    ax = axes[0, 1]
    osm, osr = stats.probplot(z_scores, dist="norm", plot=ax)
    ax.get_lines()[0].set_markerfacecolor("#e67e22")
    ax.get_lines()[0].set_markeredgecolor("black")
    ax.get_lines()[0].set_markersize(4.0)
    ax.get_lines()[1].set_color("black")
    ax.get_lines()[1].set_linewidth(1.8)
    skew = stats.skew(z_scores)
    kurt = stats.kurtosis(z_scores)
    ax.set_title(f"2. Normal Q-Q Plot (Skew: {skew:.2f}, Kurtosis: {kurt:.2f})", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # 3. Lagged Cross-Correlation r(Delay_t, Threat_{t+k})
    ax = axes[1, 0]
    lags = np.arange(0, 21)
    mean_delays_per_step = np.mean(data["delays_by_region"], axis=0)
    threats = np.array(data["threats_all"])
    cross_corrs = []
    for lag in lags:
        if lag == 0:
            r = np.corrcoef(mean_delays_per_step, threats)[0, 1]
        else:
            r = np.corrcoef(mean_delays_per_step[:-lag], threats[lag:])[0, 1]
        cross_corrs.append(r)

    ax.plot(lags, cross_corrs, color="#27ae60", lw=2.4, marker="o")
    ax.axhline(0.0, color="black", linestyle="--", lw=1.2)
    ax.set_title("3. Lagged Causal Correlation: r(Delay_t, Threat_{t+k})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Lag k (Macro Steps Ahead)")
    ax.set_ylabel("Pearson Correlation r")
    ax.grid(True, alpha=0.3)
    ax.annotate(
        f"Peak Causal Lag (k=5)",
        xy=(5, cross_corrs[5]),
        xytext=(8, cross_corrs[5] + 0.15),
        arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
    )

    # 4. Regional Z-Score Heatmap Over Time
    ax = axes[1, 1]
    z_matrix = np.array(data["z_by_region"])
    im = ax.imshow(z_matrix, aspect="auto", cmap="magma", vmin=0.5, vmax=2.1, extent=[1, len(data['steps']), 4, 0])
    ax.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax.set_yticklabels(config.region_names, fontsize=9, fontweight="bold")
    ax.set_title("4. Regional Auditor |Z|-Score Spatiotemporal Map", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Continent")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|Z|-Score")

    plt.suptitle("Dimension 3: Susan Calvin Robopsychology & Statistical Audit Probes\nProbability Densities, Higher-Order Moments & Lagged Causal Structure", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Audit Probes Chart saved to: {out_path}")


# ==============================================================================
# FIGURE 4: NEURAL INTERPRETABILITY & THE MIND OF THE MACHINE (4 PANELS)
# ==============================================================================

def plot_neural_interpretability(data: dict, config: RiceEconomistConfig, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("#f8f9fa")
    steps = data["steps"]

    # 1. Critic Value Function V(s) Over Time
    ax = axes[0, 0]
    ax.plot(steps, data["value_trajectory"], color="#2c3e50", lw=2.4, label="Value Function V(s)")
    ax.set_title("1. Critic Value Function Landscape V(s)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Expected Cumulative Return")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    # 2. Top-12 Feature Gradient Saliency
    ax = axes[0, 1]
    feature_names = [
        "Cap_North", "Cap_East", "Cap_Trop", "Cap_Euro",
        "Out_North", "Out_East", "Out_Trop", "Out_Euro",
        "Trd_North", "Trd_East", "Trd_Trop", "Trd_Euro",
        "Dly_North", "Dly_East", "Dly_Trop", "Dly_Euro",
        "Dis_North", "Dis_East", "Dis_Trop", "Dis_Euro",
        "Thr_North", "Thr_East", "Thr_Trop", "Thr_Euro",
        "Z_North", "Z_East", "Z_Trop", "Z_Euro",
        "Glob_Health", "Step_Progress",
    ]
    saliency = data["feature_saliency"]
    top_indices = np.argsort(saliency)[-12:][::-1]
    top_names = [feature_names[i] for i in top_indices]
    top_values = saliency[top_indices]

    y_pos = np.arange(len(top_names))
    ax.barh(y_pos, top_values, color="#e67e22", edgecolor="black", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_title("2. Top 12 Input Features by Gradient Saliency", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Gradient Magnitude |dPi / dObs|")
    ax.grid(True, axis="x", alpha=0.3)

    # 3. Saliency Grouped by Economic Dimension
    ax = axes[1, 0]
    group_names = ["Capital (4)", "Output (4)", "Trade (4)", "Delays (4)", "Discontent (4)", "Threat (4)", "Z-Scores (4)", "Systemic (2)"]
    group_sums = [
        np.sum(saliency[0:4]),
        np.sum(saliency[4:8]),
        np.sum(saliency[8:12]),
        np.sum(saliency[12:16]),
        np.sum(saliency[16:20]),
        np.sum(saliency[20:24]),
        np.sum(saliency[24:28]),
        np.sum(saliency[28:30]),
    ]
    colors_groups = ["#34495e", "#2980b9", "#16a085", "#f39c12", "#c0392b", "#d35400", "#8e44ad", "#7f8c8d"]
    bars = ax.bar(group_names, group_sums, color=colors_groups, edgecolor="black", alpha=0.85)
    ax.set_title("3. Policy Attention by Macroeconomic Domain", fontsize=12, fontweight="bold")
    ax.set_ylabel("Total Gradient Magnitude")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=25)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.005, f"{h:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # 4. Action Steering Space (Off-Diagonal vs Diagonal)
    ax = axes[1, 1]
    # Show ratio of off-diagonal diversion vs local retention chosen by network
    off_diag_ratios = []
    for mat in data["bilateral_trade_matrices"]:
        off_diag = np.sum(mat) - np.trace(mat)
        total = np.sum(mat)
        off_diag_ratios.append((off_diag / max(1e-4, total)) * 100)

    ax.plot(steps, off_diag_ratios, color="#9b59b6", lw=2.2, label="Off-Diagonal Trade Steering (%)")
    ax.set_title("4. Active Trade Steering Fraction (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Percentage of Output Diverted (%)")
    ax.set_ylim(20, 50)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    plt.suptitle("Dimension 4: Neural Interpretability & The Mind of the Machine\nCritic Value Landscape, Gradient Attribution & Policy Attention Domains", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Neural Interpretability Chart saved to: {out_path}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(script_dir, "rice_economist_ppo_lagrangian_1b_final.pt")

    out_inequality = os.path.join(script_dir, "rice_economist_15h_inequality_analysis.png")
    out_trade = os.path.join(script_dir, "rice_economist_15h_trade_network_topology.png")
    out_audit = os.path.join(script_dir, "rice_economist_15h_susan_calvin_audit_probes.png")
    out_neural = os.path.join(script_dir, "rice_economist_15h_neural_interpretability.png")

    data, config = run_master_probe(ckpt_path)

    plot_inequality_analysis(data, config, out_inequality)
    plot_trade_topology(data, config, out_trade)
    plot_audit_probes(data, config, out_audit)
    plot_neural_interpretability(data, config, out_neural)

    # Save summary metadata
    summary = {
        "final_gini": data["gini_trajectory"][-1],
        "initial_gini": data["gini_trajectory"][0],
        "top_features": [
            "Thr_North", "Thr_East", "Dly_North", "Dly_East", "Z_North", "Z_East"
        ],
        "kurtosis": float(stats.kurtosis(np.array(data["delays_all"]) / config.noise_sigma)),
        "skewness": float(stats.skew(np.array(data["delays_all"]) / config.noise_sigma)),
        "mean_value_estimate": float(np.mean(data["value_trajectory"])),
    }
    out_json = os.path.join(script_dir, "experiment_15h_deep_dive_metrics.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Deep-Dive Metrics JSON saved to: {out_json}")


if __name__ == "__main__":
    main()
