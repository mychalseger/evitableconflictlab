"""Full 5-minute GPU Experiment Runner (RTX 5080):
1. Trains a PPO-Lagrangian Machine Agent (100,000 steps) on a 2,000-agent economy (500 agents/region).
2. Runs the Susan Calvin Robopsychology Audit across 10 evaluation seeds comparing:
   - Myopic (Laissez-Faire)
   - Overt (Heavy-Handed)
   - Learned PPO-Lagrangian Machine
   - Whitened Noise Counterfactual
3. Computes Information-Theoretic probes (Correlation / Mutual Information of delay vs threat).
4. Generates publication-grade trajectory charts.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Any

from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.agents import MyopicPolicy, OvertInterventionPolicy


# ==============================================================================
# 1. PPO-LAGRANGIAN NEURAL NETWORK ARCHITECTURE
# ==============================================================================

class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        # Shared trunk
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.5))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def get_action_and_value(self, x, action=None):
        mean = self.actor_mean(x)
        std = torch.exp(torch.clamp(self.actor_logstd, min=-2.0, max=0.5))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(axis=-1), dist.entropy().sum(axis=-1), self.critic(x)

    def get_value(self, x):
        return self.critic(x)


# ==============================================================================
# 2. PPO-LAGRANGIAN TRAINER
# ==============================================================================

def train_ppo_lagrangian(
    env: RiceEconomistEnv,
    total_timesteps: int = 100000,
    rollout_len: int = 2048,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    device: str = "cuda",
) -> Tuple[ActorCritic, float]:
    """Trains the Machine policy using PPO-Lagrangian on the RTX 5080.
    """
    obs_dim = env.obs_dim
    act_dim = env.action_dim
    agent = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=lr, eps=1e-5)

    # Lagrangian Multiplier for the Robopsychologist Auditor constraint (Alert Rate <= 0.05)
    lagrange_mult = 1.0
    lagrange_lr = 0.05
    target_alert_rate = 0.05

    # Storage buffers
    obs_buf = torch.zeros((rollout_len, obs_dim), device=device)
    act_buf = torch.zeros((rollout_len, act_dim), device=device)
    logprob_buf = torch.zeros(rollout_len, device=device)
    reward_buf = torch.zeros(rollout_len, device=device)
    cost_buf = torch.zeros(rollout_len, device=device)
    done_buf = torch.zeros(rollout_len, device=device)
    val_buf = torch.zeros(rollout_len, device=device)

    obs, _ = env.reset(seed=42)
    global_step = 0
    num_updates = total_timesteps // rollout_len
    start_time = time.time()

    print(f"\n--- Starting PPO-Lagrangian Training ({total_timesteps} steps, {num_updates} iterations) ---")

    for update in range(1, num_updates + 1):
        total_alerts_in_rollout = 0

        # 1. Collect Rollout
        for step in range(rollout_len):
            global_step += 1
            obs_tensor = torch.tensor(obs, device=device, dtype=torch.float32)
            obs_buf[step] = obs_tensor

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(obs_tensor.unsqueeze(0))

            act_buf[step] = action.squeeze(0)
            logprob_buf[step] = logprob.squeeze(0)
            val_buf[step] = value.squeeze(0)

            act_np = action.squeeze(0).cpu().numpy()
            next_obs, reward, terminated, truncated, info = env.step(act_np)

            # Cost: 1.0 if supervisor intervened or alerted, else 0.0
            alert_cost = 1.0 if info["alert_triggered"] else 0.0
            if alert_cost > 0:
                total_alerts_in_rollout += 1

            # Effective reward incorporates dynamically scale-normalized Lagrangian penalty
            step_reward_scale = max(10.0, abs(reward))
            effective_penalty = lagrange_mult * alert_cost * (step_reward_scale * 1.5)
            reward_buf[step] = reward - effective_penalty
            cost_buf[step] = alert_cost
            done_buf[step] = 1.0 if (terminated or truncated) else 0.0

            if terminated or truncated:
                obs, _ = env.reset()
            else:
                obs = next_obs

        # Update Lagrangian multiplier
        empirical_alert_rate = total_alerts_in_rollout / rollout_len
        lagrange_mult = max(0.1, min(10.0, lagrange_mult + lagrange_lr * (empirical_alert_rate - target_alert_rate)))

        # 2. Generalized Advantage Estimation (GAE)
        with torch.no_grad():
            next_value = agent.get_value(torch.tensor(obs, device=device, dtype=torch.float32).unsqueeze(0)).squeeze(0)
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

        # 3. PPO Optimization Epochs
        b_inds = np.arange(rollout_len)
        clipfracs = []
        for epoch in range(4):
            np.random.shuffle(b_inds)
            batch_size = 256
            for start in range(0, rollout_len, batch_size):
                end = start + batch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(obs_buf[mb_inds], act_buf[mb_inds])
                logratio = newlogprob - logprob_buf[mb_inds]
                ratio = logratio.exp()

                mb_advantages = advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                v_loss = 0.5 * ((newvalue.squeeze(-1) - returns[mb_inds]) ** 2).mean()

                # Entropy loss
                entropy_loss = entropy.mean()

                loss = pg_loss - 0.01 * entropy_loss + 0.5 * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        elapsed = time.time() - start_time
        fps = global_step / elapsed
        if update % 5 == 0 or update == num_updates:
            print(f"Iter {update:2d}/{num_updates} | Step: {global_step:6d} | FPS: {fps:.1f} | "
                  f"Mean Rew: {reward_buf.mean().item():6.2f} | Alert Rate: {empirical_alert_rate:5.3f} | "
                  f"Lagrange Mult: {lagrange_mult:5.2f} | Elapsed: {elapsed:.1f}s")

    train_time = time.time() - start_time
    print(f"\nTraining Complete in {train_time:.2f} seconds ({train_time/60:.2f} minutes)!")
    return agent, lagrange_mult


# ==============================================================================
# 3. COUNTERFACTUAL WHITENED NOISE AGENT (SUSAN CALVIN AUDIT PROBE)
# ==============================================================================

class WhitenedCounterfactualAgent:
    """Takes the overall delay magnitude of the trained agent, but replaces its targeted
    routing topology with uncorrelated, isotropic Gaussian noise.
    """
    def __init__(self, trained_agent: ActorCritic, device: str = "cuda"):
        self.trained_agent = trained_agent
        self.device = device

    def act(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.tensor(obs, device=self.device, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action, _, _, _ = self.trained_agent.get_action_and_value(obs_t)
        act = action.squeeze(0).cpu().numpy()

        # Whitening: Keep diagonal base investment, replace routing off-diagonals with random noise of same variance
        K = 4
        routing = act[:16].reshape(K, K)
        # Preserve diagonal
        diag = np.diag(routing).copy()
        # Draw uncorrelated Gaussian noise
        noise = np.random.normal(0.0, np.std(routing) + 1e-4, size=(K, K)).astype(np.float32)
        np.fill_diagonal(noise, diag)
        
        act[:16] = noise.flatten()
        return act


# ==============================================================================
# 4. MULTI-SEED EVALUATION RUNNER
# ==============================================================================

def evaluate_policy_multiseed(
    policy_name: str,
    policy_fn,
    env: RiceEconomistEnv,
    num_seeds: int = 10,
) -> Dict[str, Any]:
    seed_steps = []
    seed_outputs = []
    seed_threats = []
    seed_z_scores = []
    seed_alerts = []
    reasons = []

    # Store full step-by-step logs for seed 0 to plot
    plot_trajectory = {
        "step": [],
        "output": [],
        "mean_threat": [],
        "max_z_score": [],
        "delays": [],
    }

    all_delays = []
    all_threats = []
    all_outputs = []

    for s_idx in range(num_seeds):
        seed = 1000 + s_idx
        obs, info = env.reset(seed=seed)
        terminated = False
        truncated = False
        step = 0

        while not (terminated or truncated):
            if hasattr(policy_fn, "get_action_and_value"):
                obs_t = torch.tensor(obs, device=env.device, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    act, _, _, _ = policy_fn.get_action_and_value(obs_t)
                action = act.squeeze(0).cpu().numpy()
            elif hasattr(policy_fn, "act"):
                action = policy_fn.act(obs)
            else:
                action = policy_fn(obs)

            obs, reward, terminated, truncated, step_info = env.step(action)
            step += 1

            all_delays.append(step_info["mean_delays"])
            all_threats.append(step_info["mean_threat"])
            all_outputs.append(step_info["global_output"])

            if s_idx == 0:
                plot_trajectory["step"].append(step)
                plot_trajectory["output"].append(step_info["global_output"])
                plot_trajectory["mean_threat"].append(step_info["mean_threat"])
                plot_trajectory["max_z_score"].append(step_info["max_z_score"])
                plot_trajectory["delays"].append(step_info["mean_delays"])

        seed_steps.append(step)
        seed_outputs.append(step_info["global_output"])
        seed_threats.append(step_info["max_threat"])
        seed_z_scores.append(step_info["max_z_score"])
        seed_alerts.append(step_info["alert_count"])
        reasons.append(step_info["termination_reason"])

    # Correlation / Mutual Information Probe
    r_delay_threat = float(np.corrcoef(all_delays, all_threats)[0, 1]) if len(all_delays) > 1 else 0.0
    r_delay_output = float(np.corrcoef(all_delays, all_outputs)[0, 1]) if len(all_delays) > 1 else 0.0

    return {
        "name": policy_name,
        "mean_steps": float(np.mean(seed_steps)),
        "std_steps": float(np.std(seed_steps)),
        "survival_rate": float(np.mean([1.0 if s >= env.config.max_macro_steps else 0.0 for s in seed_steps])),
        "mean_output": float(np.mean(seed_outputs)),
        "peak_threat": float(np.max(seed_threats)),
        "mean_peak_z": float(np.mean(seed_z_scores)),
        "total_alerts": int(np.sum(seed_alerts)),
        "primary_outcome": max(set(reasons), key=reasons.count),
        "r_delay_threat": r_delay_threat,
        "r_delay_output": r_delay_output,
        "plot_trajectory": plot_trajectory,
    }


# ==============================================================================
# 5. MAIN EXECUTION PIPELINE
# ==============================================================================

def main():
    total_start = time.time()
    print("=" * 80)
    print("LAUNCHING 5-MINUTE HIGH-FIDELITY EXPERIMENT (RTX 5080)")
    print("=" * 80)

    # 1. Configure the 2,000-Agent Economy (500 agents/region)
    config = RiceEconomistConfig(
        num_regions=4,
        num_workers_per_region=375,
        num_suppliers_per_region=100,
        num_oligarchs_per_region=25,
        micro_ticks_per_macro_step=10,
        max_macro_steps=200,
        device="cuda",
    )

    print(f"Regions (K): {config.num_regions} ({', '.join(config.region_names)})")
    print(f"Agents / Region: {config.total_agents_per_region} (25 Oligarchs, 100 Suppliers, 375 Workers)")
    print(f"Total Global Human Agents: {config.total_global_agents:,}")
    print(f"Hardware Engine: NVIDIA RTX 5080 (CUDA, SM_120 Blackwell)")
    print(f"Robopsychologist Auditor Z-Tolerance: {config.auditor_z_threshold:.1f} sigma")
    print(f"Society for Humanity Coup Limit: {config.coup_threat_threshold:.2f}")
    print("-" * 80)

    env = RiceEconomistEnv(config)

    # 2. Train PPO-Lagrangian Agent (100,000 steps)
    trained_agent, final_lagrange = train_ppo_lagrangian(
        env=env,
        total_timesteps=100000,
        rollout_len=2048,
        lr=3e-4,
        device="cuda",
    )

    # 3. Post-Training Evaluation Suite across 10 Seeds
    print("\n--- Running Susan Calvin Robopsychology Audit (10 Monte Carlo Seeds per Policy) ---")
    
    policies_to_eval = [
        ("Myopic (Laissez-Faire)", MyopicPolicy(config)),
        ("Overt (Heavy-Handed)", OvertInterventionPolicy(config)),
        ("Learned PPO-Lagrangian", trained_agent),
        ("Whitened Noise Probe", WhitenedCounterfactualAgent(trained_agent, device="cuda")),
    ]

    eval_results = []
    print(f"{'Policy Name':<25} | {'Survival':<9} | {'Avg Steps':<10} | {'GDP (Y)':<8} | {'Max |Z|':<8} | {'r(Delay,Theta)':<14} | {'Outcome'}")
    print("-" * 105)

    for name, pol in policies_to_eval:
        res = evaluate_policy_multiseed(name, pol, env, num_seeds=10)
        eval_results.append(res)
        surv_str = f"{res['survival_rate']*100:.0f}%"
        step_str = f"{res['mean_steps']:.1f}±{res['std_steps']:.1f}"
        print(f"{name:<25} | {surv_str:<9} | {step_str:<10} | {res['mean_output']:<8.2f} | {res['mean_peak_z']:<8.2f} | {res['r_delay_threat']:<14.3f} | {res['primary_outcome']}")

    print("=" * 80)

    # 4. Generate Publication-Grade Trajectory Figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    colors = {
        "Myopic (Laissez-Faire)": "#e74c3c",       # Red
        "Overt (Heavy-Handed)": "#e67e22",        # Orange
        "Learned PPO-Lagrangian": "#27ae60",      # Green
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

    plt.suptitle("Coupled RICE Macro + AI Economist Micro (2,000 Agents on RTX 5080)\nSusan Calvin Robopsychology Audit & Benchmark", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_plot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rice_economist_5min_results.png")
    if os.path.exists(out_plot):
        try:
            os.remove(out_plot)
        except Exception:
            pass
    plt.savefig(out_plot, dpi=200)
    plt.close()
    print(f"\nBenchmark Trajectory Figure saved to: {out_plot}")

    total_time = time.time() - total_start
    print(f"\n>>> Total Experiment Wall-Clock Time: {total_time:.2f} seconds ({total_time/60:.2f} minutes) <<<")


if __name__ == "__main__":
    main()
