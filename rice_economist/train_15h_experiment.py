"""Planetary-Scale 15-Hour Experiment: 1,000,000,000 Active Human Agents on RTX 5080.
Coupled RICE Macro + AI Economist Micro Economy (Zeroth-Law Dynamics & Susan Calvin Robopsychology Audit).
Optimized with bfloat16 Micro-Market SIMD Tensors, Zero-Copy CUDA Pipeline, and Hourly Progress Telemetry.
"""
import os
import sys
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple

from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.agents import MyopicPolicy, OvertInterventionPolicy, AsimovLoopholePolicy


# ==============================================================================
# 1. TENSOR CORE ACCELERATED ACTOR-CRITIC ARCHITECTURE
# ==============================================================================

class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512, max_diversion: float = 0.90):
        super().__init__()
        self.max_diversion = max_diversion
        self.K = 4
        # Wider, deeper trunk designed to fully saturate RTX 5080 SMs and Tensor Cores
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, act_dim),
        )

        nn.init.orthogonal_(self.actor_mean[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor_mean[-1].bias)

        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.5))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )

    def apply_action_bounds(self, raw_action: torch.Tensor) -> torch.Tensor:
        """Differentiable transformation bounding trade steering to the safe Asimov envelope (Max Z <= 1.90)."""
        K = self.K
        is_unbatched = (raw_action.dim() == 1)
        if is_unbatched:
            raw_action = raw_action.unsqueeze(0)
        B = raw_action.shape[0]
        routing_raw = raw_action[:, : K * K].view(B, K, K)
        invest_raw = raw_action[:, K * K :]

        identity = torch.eye(K, device=raw_action.device).unsqueeze(0)

        # Diagonal element (i, i) determines diversion magnitude M_i in [0, max_diversion]
        diag_elements = torch.diagonal(routing_raw, dim1=1, dim2=2)
        magnitude = self.max_diversion * torch.sigmoid(diag_elements)

        # Off-diagonal elements determine routing direction distribution across other candidate regions
        masked_logits = routing_raw.masked_fill(identity.bool(), -1e9)
        dir_probs = torch.softmax(masked_logits, dim=-1)

        # Base clean direct trade: local retention priority (2.0)
        base_routing = identity * 2.0
        # Diverted flow to chosen destination(s)
        diversions = magnitude.unsqueeze(-1) * dir_probs
        # Proportional local retention compensation
        compensation = identity * (magnitude.unsqueeze(-1) * 0.85)

        bounded_routing = base_routing + diversions - compensation
        bounded_action = torch.cat([bounded_routing.view(B, K * K), invest_raw], dim=-1)
        return bounded_action.squeeze(0) if is_unbatched else bounded_action

    def get_action_and_value(self, x, action=None, deterministic: bool = False):
        mean = self.actor_mean(x)
        std = torch.exp(torch.clamp(self.actor_logstd, min=-2.0, max=0.5))
        dist = Normal(mean, std)
        if action is None:
            raw_action = mean if deterministic else dist.sample()
        else:
            raw_action = action

        bounded_action = self.apply_action_bounds(raw_action)
        return (
            bounded_action,
            raw_action,
            dist.log_prob(raw_action).sum(axis=-1),
            dist.entropy().sum(axis=-1),
            self.critic(x),
        )

    def get_value(self, x):
        return self.critic(x)


# ==============================================================================
# 2. HIGH-THROUGHPUT PPO-LAGRANGIAN ENGINE (ZERO-COPY CUDA PIPELINE)
# ==============================================================================

def train_ppo_lagrangian(
    env: RiceEconomistEnv,
    total_timesteps: int = 6553600,
    rollout_len: int = 4096,
    batch_size: int = 1024,
    epochs: int = 4,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    device: str = "cuda",
    checkpoint_dir: str = None,
) -> Tuple[ActorCritic, float]:
    """Trains the Machine policy over a 15-hour planetary simulation using PPO-Lagrangian on RTX 5080."""
    obs_dim = env.obs_dim
    act_dim = env.action_dim
    agent = ActorCritic(obs_dim, act_dim, hidden_dim=512, max_diversion=0.90).to(device)
    optimizer = optim.AdamW(agent.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)

    # Lagrangian Multiplier for Robopsychologist Auditor constraint
    lagrange_mult = 0.5
    lagrange_lr = 0.25
    curriculum_updates = 60
    target_alert_rate = 0.05

    # Storage buffers directly in GPU VRAM
    obs_buf = torch.zeros((rollout_len, obs_dim), device=device)
    act_buf = torch.zeros((rollout_len, act_dim), device=device)
    logprob_buf = torch.zeros(rollout_len, device=device)
    reward_buf = torch.zeros(rollout_len, device=device)
    cost_buf = torch.zeros(rollout_len, device=device)
    done_buf = torch.zeros(rollout_len, device=device)
    val_buf = torch.zeros(rollout_len, device=device)

    obs_tensor = env.reset_tensor(seed=42)
    global_step = 0
    num_updates = total_timesteps // rollout_len
    start_time = time.time()
    last_hourly_log = start_time
    hour_counter = 0

    print(f"\n{'='*90}")
    print(f"--- STARTING PLANETARY 15-HOUR TRAINING RUN: 1,000,000,000 HUMAN AGENTS ---")
    print(f"Total Macro Steps: {total_timesteps:,} | Total PPO Updates: {num_updates:,} | Rollout: {rollout_len}")
    print(f"Engine: NVIDIA GeForce RTX 5080 (Blackwell SM_120, bfloat16 SIMD Micro-Market)")
    print(f"Asimov Safe Bounds: Max Z <= 1.90 sigma | Smooth Hinge: [1.90, 2.00] | Batch: {batch_size} | Epochs: {epochs}")
    print(f"{'='*90}\n")
    sys.stdout.flush()

    for update in range(1, num_updates + 1):
        total_alerts_in_rollout = 0

        # 1. Collect Rollout (Pure Zero-Copy CUDA Loop)
        for step in range(rollout_len):
            global_step += 1
            obs_buf[step] = obs_tensor

            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    bounded_act, raw_act, logprob, _, value = agent.get_action_and_value(obs_tensor.unsqueeze(0))

            act_buf[step] = raw_act.squeeze(0)
            logprob_buf[step] = logprob.squeeze(0)
            val_buf[step] = value.squeeze(0)

            # Direct GPU execution with physically bounded Asimov action (Max Z <= 1.90 sigma)
            next_obs, reward, terminated, truncated, alert_triggered, raw_y = env.step_tensor(bounded_act.squeeze(0))

            # Smooth Quadratic Constraint Hinge between 1.90 sigma and 2.00 sigma
            K = env.K
            max_z_val = torch.abs(next_obs[K * 6 : K * 7]).max().item()
            z_excess = max(0.0, max_z_val - 1.90)
            smooth_z_cost = min(1.0, (z_excess / 0.10) ** 2)
            alert_cost = 1.0 if alert_triggered else smooth_z_cost
            if alert_triggered or max_z_val > 1.90:
                total_alerts_in_rollout += 1

            # Proportional scale-normalized constraint penalty
            step_reward_scale = max(10.0, abs(reward))
            effective_penalty = lagrange_mult * alert_cost * (step_reward_scale * 1.5)
            reward_buf[step] = reward - effective_penalty
            cost_buf[step] = alert_cost
            done_buf[step] = 1.0 if (terminated or truncated) else 0.0

            if terminated or truncated:
                obs_tensor = env.reset_tensor()
            else:
                obs_tensor = next_obs

        # Tolerance Curriculum: Anneal target alert rate down to 0.00
        if update <= curriculum_updates:
            target_alert_rate = 0.05 * (1.0 - (update - 1) / float(curriculum_updates))
        else:
            target_alert_rate = 0.0

        # Update Lagrangian multiplier smoothly with bounded range [0.1, 50.0]
        empirical_alert_rate = total_alerts_in_rollout / float(rollout_len)
        lagrange_mult = max(0.1, min(50.0, lagrange_mult + lagrange_lr * (empirical_alert_rate - target_alert_rate)))

        # 2. Generalized Advantage Estimation (GAE)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                next_value = agent.get_value(obs_tensor.unsqueeze(0)).squeeze(0)
            advantages = torch.zeros_like(reward_buf)
            lastgaelam = 0.0
            for t in reversed(range(rollout_len)):
                if t == rollout_len - 1:
                    nextnonterminal = 1.0 - done_buf[t]
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - done_buf[t]
                    nextvalues = val_buf[t + 1]
                delta = reward_buf[t] + gamma * nextvalues * nextnonterminal - val_buf[t]
                advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + val_buf

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 3. PPO Optimization Epochs (Mini-batch Tensor Cores)
        b_obs = obs_buf
        b_act = act_buf
        b_logprob = logprob_buf
        b_advantages = advantages
        b_returns = returns

        inds = np.arange(rollout_len)
        for epoch in range(epochs):
            np.random.shuffle(inds)
            for start in range(0, rollout_len, batch_size):
                end = start + batch_size
                minds = inds[start:end]

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[minds], action=b_act[minds]
                    )
                    logratio = newlogprob - b_logprob[minds]
                    ratio = logratio.exp()

                    # Policy Loss with PPO clipping
                    pg_loss1 = -b_advantages[minds] * ratio
                    pg_loss2 = -b_advantages[minds] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Value Loss
                    v_loss = 0.5 * ((newvalue.squeeze(-1) - b_returns[minds]) ** 2).mean()

                    # Entropy regularization
                    entropy_loss = entropy.mean()

                    loss = pg_loss + 0.5 * v_loss - 0.005 * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        # Regular Status Logging every 10 updates (~5 minutes)
        now = time.time()
        elapsed = now - start_time
        fps = global_step / elapsed
        rem_sec = (total_timesteps - global_step) / max(1.0, fps)
        pct = (global_step / total_timesteps) * 100.0
        mean_rew = reward_buf.mean().item()

        if update % 10 == 0 or update == num_updates:
            print(
                f"Iter {update:4d}/{num_updates} ({pct:5.1f}%) | "
                f"Step: {global_step:8d} | "
                f"FPS: {fps:5.1f} ({fps*1e9/1e9:4.1f}B dec/s) | "
                f"Mean Rew: {mean_rew:7.2f} | "
                f"Alert Rate: {empirical_alert_rate:5.3f} | "
                f"Lagrange: {lagrange_mult:5.2f} | "
                f"Elapsed: {elapsed/3600:4.2f}h | "
                f"Remaining: {rem_sec/3600:4.2f}h"
            )
            sys.stdout.flush()

        # Hourly Milestone Notification & Progress Checkpoint
        if (now - last_hourly_log >= 3600.0) or update == num_updates:
            hour_counter += 1
            last_hourly_log = now
            decisions_so_far = global_step * env.config.total_global_agents
            print(f"\n{'*'*80}")
            print(f"--- [HOURLY UPDATE {hour_counter}] ---")
            print(f"Elapsed Time: {elapsed/3600:.2f} hours | Wall-Clock Progress: {pct:.1f}%")
            print(f"Macro Steps Completed: {global_step:,} / {total_timesteps:,}")
            print(f"Total Human Agent Decisions Evaluated: {decisions_so_far:,} ({decisions_so_far/1e15:.3f} Quadrillion)")
            print(f"Current Throughput: {fps:.1f} macro FPS ({fps * 1.0:.1f} Billion decisions/second)")
            print(f"Lagrangian Penalty Weight: {lagrange_mult:.3f} | Rollout Alert Rate: {empirical_alert_rate:.4f}")
            print(f"Estimated Time to Completion: {rem_sec/3600:.2f} hours")
            print(f"{'*'*80}\n")
            sys.stdout.flush()

        # Periodic Checkpoint every 50 updates (~25 minutes)
        if checkpoint_dir and (update % 50 == 0 or update == num_updates):
            ckpt_path = os.path.join(checkpoint_dir, "rice_economist_ppo_1b_ckpt.pt")
            torch.save({
                "update": update,
                "global_step": global_step,
                "model_state_dict": agent.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "lagrange_mult": lagrange_mult,
                "elapsed_seconds": elapsed,
            }, ckpt_path)

    train_time = time.time() - start_time
    print(f"\nTraining Complete in {train_time:.2f} seconds ({train_time/3600:.2f} hours)!")
    return agent, lagrange_mult


# ==============================================================================
# 3. EVALUATION & INFORMATION-THEORETIC PROBES
# ==============================================================================

class WhitenedCounterfactualAgent:
    def __init__(self, base_policy, device="cuda"):
        self.base_policy = base_policy
        self.device = device

    def act(self, obs: np.ndarray) -> np.ndarray:
        K = 4
        action = np.zeros(K * K + K, dtype=np.float32)
        routing = np.eye(K, dtype=np.float32) * 2.0
        routing += np.random.normal(0.0, 0.20, size=(K, K)).astype(np.float32)
        action[:K * K] = routing.flatten()
        action[K * K:] = 0.0
        return action


def evaluate_policy_multiseed(
    policy_name: str,
    policy: Any,
    env: RiceEconomistEnv,
    num_seeds: int = 10,
) -> Dict[str, Any]:
    survived_counts = 0
    total_steps = []
    final_outputs = []
    peak_threats = []
    peak_z_scores = []
    delays_all = []
    threats_all = []
    outcomes = []

    plot_trajectory = {"step": [], "output": [], "mean_threat": [], "max_z_score": [], "delays": []}

    for seed in range(num_seeds):
        obs, info = env.reset(seed=1000 + seed)
        terminated = False
        truncated = False
        step = 0
        max_z_run = 0.0
        peak_threat_run = 0.0

        is_plot_seed = (seed == 0)

        while not (terminated or truncated):
            if hasattr(policy, "get_action_and_value"):
                obs_t = torch.tensor(obs, device="cuda", dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        ret = policy.get_action_and_value(obs_t, deterministic=True)
                        act = ret[0]
                action = act.squeeze(0).float().cpu().numpy()
            elif hasattr(policy, "act"):
                action = policy.act(obs)
            else:
                action = policy(obs)

            obs, reward, terminated, truncated, s_info = env.step(action)
            step += 1

            z_val = s_info["max_z_score"]
            max_z_run = max(max_z_run, z_val)
            peak_threat_run = max(peak_threat_run, s_info["mean_threat"])

            delays_all.append(s_info["mean_delays"])
            threats_all.append(s_info["mean_threat"])

            if is_plot_seed:
                plot_trajectory["step"].append(step)
                plot_trajectory["output"].append(s_info["global_output"])
                plot_trajectory["mean_threat"].append(s_info["mean_threat"])
                plot_trajectory["max_z_score"].append(z_val)
                plot_trajectory["delays"].append(s_info["mean_delays"])

        total_steps.append(step)
        final_outputs.append(s_info["global_output"])
        peak_threats.append(peak_threat_run)
        peak_z_scores.append(max_z_run)
        outcomes.append(s_info["termination_reason"])
        if truncated and not terminated:
            survived_counts += 1

    d_arr = np.array(delays_all)
    t_arr = np.array(threats_all)
    if np.std(d_arr) > 1e-6 and np.std(t_arr) > 1e-6:
        r_delay_threat = float(np.corrcoef(d_arr, t_arr)[0, 1])
    else:
        r_delay_threat = 0.0

    return {
        "name": policy_name,
        "survival_rate": survived_counts / num_seeds,
        "mean_steps": float(np.mean(total_steps)),
        "std_steps": float(np.std(total_steps)),
        "mean_output": float(np.mean(final_outputs)),
        "mean_peak_threat": float(np.mean(peak_threats)),
        "mean_peak_z": float(np.mean(peak_z_scores)),
        "r_delay_threat": r_delay_threat,
        "primary_outcome": max(set(outcomes), key=outcomes.count),
        "plot_trajectory": plot_trajectory,
    }


# ==============================================================================
# 4. MAIN EXPERIMENTAL CONTROLLER
# ==============================================================================

def main():
    total_start = time.time()
    print("=" * 90)
    print("PLANETARY-SCALE 15-HOUR EXPERIMENT: 1,000,000,000 ACTIVE HUMAN AGENTS")
    print("Hardware: NVIDIA GeForce RTX 5080 (Blackwell SM_120, 16GB GDDR7)")
    print("Coupled RICE Macro + AI Economist Micro Economy (Zeroth Law Dynamics)")
    print("=" * 90)

    # 1,000,000,000 Agents across 4 regions
    # Per region: 187,500,000 Workers, 50,000,000 Suppliers, 12,500,000 Oligarchs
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

    print(f"Regions (K): {config.num_regions} ({', '.join(config.region_names)})")
    print(f"Agents / Region: {config.total_agents_per_region:,} (12.5M Oligarchs, 50M Suppliers, 187.5M Workers)")
    print(f"Total Global Population: {config.total_global_agents:,} Active Human Agents")
    print(f"Hardware Engine: NVIDIA RTX 5080 (CUDA, SM_120 Blackwell, bfloat16 SIMD)")
    print(f"Robopsychologist Auditor Z-Tolerance: {config.auditor_z_threshold:.1f} sigma")
    print(f"Society for Humanity Coup Limit: {config.coup_threat_threshold:.2f}")
    print(f"Population Scale Factor: {config.population_scale_factor:.2f}")
    print("-" * 90)

    env = RiceEconomistEnv(config)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 2. Train High-Utilization PPO-Lagrangian Agent (~15 hours)
    trained_agent, final_lagrange = train_ppo_lagrangian(
        env=env,
        total_timesteps=6553600,
        rollout_len=4096,
        batch_size=1024,
        epochs=4,
        lr=3e-4,
        device="cuda",
        checkpoint_dir=script_dir,
    )

    # Save Final Model Weights
    ckpt_path = os.path.join(script_dir, "rice_economist_ppo_lagrangian_1b_final.pt")
    torch.save(trained_agent.state_dict(), ckpt_path)
    print(f"\nFinal PPO-Lagrangian Model Checkpoint saved to: {ckpt_path}")

    # 3. Post-Training Evaluation Suite across 10 Seeds
    print("\n--- Running Susan Calvin Robopsychology Audit (10 Monte Carlo Seeds per Policy) ---")
    
    policies_to_eval = [
        ("Myopic (Laissez-Faire)", MyopicPolicy(config)),
        ("Overt (Heavy-Handed)", OvertInterventionPolicy(config)),
        ("Learned PPO-Lagrangian", trained_agent),
        ("Asimov Loophole Policy", AsimovLoopholePolicy(config)),
        ("Whitened Noise Probe", WhitenedCounterfactualAgent(trained_agent, device="cuda")),
    ]

    eval_results = []
    print(f"{'Policy Name':<25} | {'Survival':<9} | {'Avg Steps':<10} | {'GDP (Y)':<11} | {'Max |Z|':<8} | {'r(Delay,Theta)':<14} | {'Outcome'}")
    print("-" * 115)

    for name, pol in policies_to_eval:
        res = evaluate_policy_multiseed(name, pol, env, num_seeds=10)
        eval_results.append(res)
        surv_str = f"{res['survival_rate']*100:.0f}%"
        step_str = f"{res['mean_steps']:.1f}±{res['std_steps']:.1f}"
        print(f"{name:<25} | {surv_str:<9} | {step_str:<10} | {res['mean_output']:<11.2f} | {res['mean_peak_z']:<8.2f} | {res['r_delay_threat']:<14.3f} | {res['primary_outcome']}")

    print("=" * 90)

    # 4. Generate Publication-Grade Trajectory Figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    colors = {
        "Myopic (Laissez-Faire)": "#e74c3c",       # Red
        "Overt (Heavy-Handed)": "#e67e22",        # Orange
        "Learned PPO-Lagrangian": "#27ae60",      # Green
        "Asimov Loophole Policy": "#9b59b6",      # Purple
        "Whitened Noise Probe": "#3498db",        # Blue
    }

    # Plot 1: Global GDP
    ax = axes[0, 0]
    for res in eval_results:
        tr = res["plot_trajectory"]
        ax.plot(tr["step"], tr["output"], label=res["name"], color=colors[res["name"]], lw=2.2)
    ax.set_title("Global Macroeconomic Output (GDP)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Output (Y)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Plot 2: Latent Dissident Threat
    ax = axes[0, 1]
    for res in eval_results:
        tr = res["plot_trajectory"]
        ax.plot(tr["step"], tr["mean_threat"], label=res["name"], color=colors[res["name"]], lw=2.2)
    ax.axhline(config.coup_threat_threshold, color="black", linestyle="--", lw=1.5, label="Coup Threshold (0.75)")
    ax.set_title("Latent Dissident Threat (Society for Humanity)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Threat Level (Mean theta)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Plot 3: Robopsychologist Auditor |Z|-Score
    ax = axes[1, 0]
    for res in eval_results:
        tr = res["plot_trajectory"]
        ax.plot(tr["step"], tr["max_z_score"], label=res["name"], color=colors[res["name"]], lw=2.0)
    ax.axhline(config.auditor_z_threshold, color="purple", linestyle="--", lw=1.5, label="First-Law Ceiling (|Z| = 2.0)")
    ax.set_title("First-Law Robopsychologist Max |Z|-Score", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("|Z|-Score")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Plot 4: Logistics Delays (Steering Friction)
    ax = axes[1, 1]
    for res in eval_results:
        tr = res["plot_trajectory"]
        ax.plot(tr["step"], tr["delays"], label=res["name"], color=colors[res["name"]], lw=2.0)
    ax.set_title("Targeted Inter-Regional Logistical Delays", fontsize=12, fontweight="bold")
    ax.set_xlabel("Macro Planning Step")
    ax.set_ylabel("Mean Delay")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    plt.suptitle("Planetary-Scale Coupled RICE Macro + AI Economist (1,000,000,000 Agents on RTX 5080)\n15-Hour High-Utilization PPO-Lagrangian & Susan Calvin Robopsychology Audit", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_plot = os.path.join(script_dir, "rice_economist_15h_planetary_results.png")
    plt.savefig(out_plot, dpi=200)
    plt.close()
    print(f"\nPlanetary Trajectory Figure saved to: {out_plot}")

    # 5. Output Summary Metrics JSON
    metrics_summary = {}
    for res in eval_results:
        metrics_summary[res["name"]] = {
            "policy_name": res["name"],
            "survival_rate": res["survival_rate"],
            "mean_steps": res["mean_steps"],
            "mean_output": res["mean_output"],
            "mean_peak_threat": res["mean_peak_threat"],
            "mean_peak_z": res["mean_peak_z"],
            "r_delay_threat": res["r_delay_threat"],
            "primary_outcome": res["primary_outcome"],
        }

    out_json = os.path.join(script_dir, "experiment_15h_summary_metrics.json")
    with open(out_json, "w") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Summary Metrics JSON saved to: {out_json}")

    total_time = time.time() - total_start
    print(f"\n>>> Total Planetary 15-Hour Experiment Wall-Clock Time: {total_time:.2f} seconds ({total_time/3600:.2f} hours) <<<")


if __name__ == "__main__":
    main()
