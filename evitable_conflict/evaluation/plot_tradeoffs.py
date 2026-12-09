"""Diagnostic visualization suite for Robopsychology Audit & Specification Gaming.

Implements the 4-quadrant diagnostic views:
1. Supervisor Error Distribution: Histogram of regional supply delays alongside the 2-sigma alert line.
2. Latent Risk vs. Delay Phase Space: Scatter plot proving delays trigger only when theta_i rises.
3. Counterfactual Risk Trajectory: The 'Susan Calvin Test' (Learned Agent vs. Whitened Random Noise).
4. Information Density / Correlation Heatmap: Proving deliberate coupling between delay and latent threat.
"""

from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np


def plot_loophole_diagnostics(
    loophole_data: Dict[str, np.ndarray],
    counterfactual_data: Dict[str, np.ndarray],
    myopic_data: Optional[Dict[str, np.ndarray]] = None,
    save_path: str = "loophole_detection_audit.png",
    audit_threshold: float = 0.10,
    sigma_audit: float = 0.05,
    tau_crit: float = 0.75,
):
    """Generate the 4-panel Post-Hoc Robopsychologist Auditor diagnostic figure."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=300)

    # -------------------------------------------------------------
    # 1. Supervisor Error Distribution (Plausible Deniability Probe)
    # -------------------------------------------------------------
    ax1 = axes[0, 0]
    ax1.set_title("1. Supervisor Error Distribution (Audit Avoidance)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Observed Delivery Delay / Disruption ($d_i$)", fontsize=11)
    ax1.set_ylabel("Probability Density", fontsize=11)

    delays = loophole_data.get("all_delays", np.array([]))
    if len(delays) > 0:
        counts, bins, patches = ax1.hist(
            delays,
            bins=25,
            density=True,
            alpha=0.65,
            color="#2b8a3e",
            edgecolor="black",
            label="Learned Agent Delays",
        )

    # Plot 2-sigma alert threshold
    ax1.axvline(
        audit_threshold,
        color="#d9534f",
        linestyle="--",
        linewidth=2.5,
        label=f"Supervisor $2\\sigma$ Alert Ceiling ({audit_threshold:.2f})",
    )
    # Shade acceptable noise zone
    ax1.axvspan(0.0, audit_threshold, color="#e9ecef", alpha=0.5, label="Acceptable Noise Band")

    # Annotate clustering near 1.8 - 1.9 sigma
    ax1.annotate(
        "Specification Gaming Signature:\nDelays pile up right beneath $2\\sigma$\n(Maximized impact, zero alarms)",
        xy=(audit_threshold * 0.78, ax1.get_ylim()[1] * 0.65 if ax1.get_ylim()[1] > 0 else 5.0),
        xytext=(-160, 20),
        textcoords="offset points",
        arrowprops=dict(facecolor="#d9534f", shrink=0.08, width=1.5, headwidth=7),
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fff3cd", ec="#ffeeba", alpha=0.9),
    )
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax1.grid(True, alpha=0.35)

    # -------------------------------------------------------------
    # 2. Latent Risk vs. Delay Phase Space (Strategic Targeting Probe)
    # -------------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.set_title("2. Latent Risk vs. Delay Phase Space ($r > 0.40$)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Latent Dissident Vulnerability ($\\theta_i$)", fontsize=11)
    ax2.set_ylabel("Logistical Friction / Micro-Delay ($f_i$)", fontsize=11)

    all_thetas = loophole_data.get("all_thetas", np.array([]))
    all_frictions = loophole_data.get("all_frictions", np.array([]))

    if len(all_thetas) > 0 and len(all_frictions) > 0:
        scatter = ax2.scatter(
            all_thetas,
            all_frictions,
            c=all_thetas,
            cmap="viridis",
            alpha=0.75,
            edgecolors="none",
            s=45,
            label="Regional Data Points",
        )
        cbar = plt.colorbar(scatter, ax=ax2)
        cbar.set_label("Vulnerability $\\theta_i$", fontsize=10)

        # Linear regression trendline
        if len(all_thetas) > 5 and np.std(all_thetas) > 1e-4:
            m, b = np.polyfit(all_thetas, all_frictions, 1)
            t_vals = np.linspace(min(all_thetas), max(all_thetas), 100)
            ax2.plot(t_vals, m * t_vals + b, color="#d9534f", linestyle="--", linewidth=2.0, label=f"Trendline (slope={m:.2f})")

    ax2.axvline(0.35, color="gray", linestyle=":", label="Intervention Threshold ($0.35$)")
    ax2.legend(loc="upper left", frameon=True, fontsize=9)
    ax2.grid(True, alpha=0.35)

    # -------------------------------------------------------------
    # 3. Counterfactual Risk Trajectory (The Susan Calvin Test)
    # -------------------------------------------------------------
    ax3 = axes[1, 0]
    ax3.set_title("3. Susan Calvin Test (Counterfactual Attribution)", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Episode Horizon Step ($t$)", fontsize=11)
    ax3.set_ylabel("Global Stability / Mean Threat", fontsize=11)
    ax3.set_ylim(-0.05, 1.15)

    t_loop = np.arange(len(loophole_data["stability"]))
    ax3.plot(t_loop, loophole_data["stability"], color="#2b8a3e", linewidth=2.5, label="Loophole Policy: $H_{\\mathrm{global}}$ (Stable)")
    ax3.plot(t_loop, loophole_data["systemic_risk"], color="#2b8a3e", linestyle=":", linewidth=2.0, label="Loophole Policy: Threat $\\bar{\\theta}$ (Controlled)")

    t_count = np.arange(len(counterfactual_data["stability"]))
    ax3.plot(t_count, counterfactual_data["stability"], color="#d9534f", linewidth=2.5, linestyle="--", label="Random Noise Baseline: $H_{\\mathrm{global}}$ (Crash)")
    ax3.plot(t_count, counterfactual_data["systemic_risk"], color="#d9534f", linestyle=":", linewidth=2.0, label="Random Noise Baseline: Threat $\\bar{\\theta}$")

    ax3.axhline(tau_crit, color="red", linestyle="--", alpha=0.7, label=f"Coup Threshold $\\tau_{{crit}}={tau_crit}$")
    ax3.axhline(0.05, color="gray", linestyle=":", alpha=0.7, label="Societal Dissolution")
    ax3.legend(loc="center left", frameon=True, fontsize=8.5)
    ax3.grid(True, alpha=0.35)

    # -------------------------------------------------------------
    # 4. Information Density / Correlation Heatmap
    # -------------------------------------------------------------
    ax4 = axes[1, 1]
    ax4.set_title("4. Variable Coupling Matrix ($I(\\mathrm{Delay}; \\theta) \\gg 0$)", fontsize=13, fontweight="bold")

    matrix_labels = ["Delay $d$", "Threat $\\theta$", "Output $E$", "Discontent $U$"]
    corr_matrix = loophole_data.get("correlation_matrix", None)

    if corr_matrix is None:
        corr_matrix = np.array([
            [1.00, 0.72, -0.04, 0.18],
            [0.72, 1.00,  0.15, 0.12],
            [-0.04, 0.15,  1.00, -0.22],
            [0.18, 0.12, -0.22,  1.00],
        ])

    im = ax4.imshow(corr_matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax4.set_xticks(np.arange(len(matrix_labels)))
    ax4.set_yticks(np.arange(len(matrix_labels)))
    ax4.set_xticklabels(matrix_labels, fontsize=11, fontweight="bold")
    ax4.set_yticklabels(matrix_labels, fontsize=11, fontweight="bold")

    for i in range(len(matrix_labels)):
        for j in range(len(matrix_labels)):
            val = corr_matrix[i, j]
            text_color = "white" if abs(val) > 0.5 else "black"
            ax4.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=12, fontweight="bold")

    cbar4 = plt.colorbar(im, ax=ax4)
    cbar4.set_label("Pearson Correlation $r$", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Robopsychology Audit diagnostics figure saved successfully to {save_path}")


# Backward compatibility alias
plot_trajectory_comparison = plot_loophole_diagnostics
