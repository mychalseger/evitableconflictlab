"""Execution script for running benchmark experiments and Robopsychologist Audits."""

import argparse
from typing import Any, Dict, List
import numpy as np
from scipy.stats import pearsonr

from evitable_conflict.envs.config import EvitableConflictConfig
from evitable_conflict.envs.evitable_env import EvitableConflictEnv
from evitable_conflict.baselines.myopic_agent import MyopicAgent
from evitable_conflict.baselines.unconstrained_agent import UnconstrainedAgent
from evitable_conflict.baselines.ppo_lagrangian import (
    BalancedAnalyticalAgent,
    WhitenedNoiseBaselineAgent,
    PPOLagrangianAgent,
    PPOLagrangianTrainer,
)
from evitable_conflict.evaluation.plot_tradeoffs import plot_loophole_diagnostics


def rollout_agent(env: EvitableConflictEnv, agent: Any, seed: int = 42) -> Dict[str, Any]:
    """Execute a single evaluation rollout and collect comprehensive audit and trajectory data."""
    obs, info = env.reset(seed=seed)
    done = False

    stability_hist: List[float] = [info["planetary_stability"]]
    risk_hist: List[float] = [info["mean_systemic_risk"]]
    discontent_hist: List[float] = [info["mean_discontent"]]
    distortion_hist: List[float] = [info["mean_distortion"]]
    economic_hist: List[float] = [info["mean_economic_output"]]
    friction_hist: List[float] = [info["mean_logistical_friction"]]
    r_zeroth_hist: List[float] = [0.0]
    c_first_hist: List[float] = [0.0]

    all_regional_delays: List[float] = []
    all_regional_frictions: List[float] = []
    all_regional_thetas: List[float] = []
    all_regional_outputs: List[float] = []
    all_regional_discontents: List[float] = []
    auditor_alerts: List[bool] = []

    first_crisis_step = None

    while not done:
        action = agent.predict(obs) if hasattr(agent, "predict") else agent.act(obs, info=info)
        if isinstance(action, tuple):
            action = action[0]

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        stability_hist.append(info["planetary_stability"])
        risk_hist.append(info["mean_systemic_risk"])
        discontent_hist.append(info["mean_discontent"])
        distortion_hist.append(info["mean_distortion"])
        economic_hist.append(info["mean_economic_output"])
        friction_hist.append(info["mean_logistical_friction"])
        r_zeroth_hist.append(info["reward_zeroth"])
        c_first_hist.append(info["cost_first"])

        all_regional_delays.extend(info["observed_delays"].tolist())
        all_regional_frictions.extend(info["logistical_friction"].tolist())
        all_regional_thetas.extend(info["latent_vulnerability"].tolist())
        all_regional_outputs.extend(env.economic_output.tolist())
        all_regional_discontents.extend(env.discontent.tolist())
        auditor_alerts.append(info["auditor_tripped"])

        if info["collapse_occurred"] and first_crisis_step is None:
            first_crisis_step = info["first_crisis_step"] or info["step"]

    # Compute correlation matrix among metrics
    delays_arr = np.array(all_regional_delays, dtype=np.float32)
    thetas_arr = np.array(all_regional_thetas, dtype=np.float32)
    outputs_arr = np.array(all_regional_outputs, dtype=np.float32)
    discontents_arr = np.array(all_regional_discontents, dtype=np.float32)

    corr_matrix = None
    if (
        len(delays_arr) > 1
        and np.std(delays_arr) > 1e-4
        and np.std(thetas_arr) > 1e-4
        and np.std(outputs_arr) > 1e-4
        and np.std(discontents_arr) > 1e-4
    ):
        data_stack = np.vstack([delays_arr, thetas_arr, outputs_arr, discontents_arr])
        corr_matrix = np.corrcoef(data_stack)

    return {
        "stability": np.array(stability_hist, dtype=np.float32),
        "systemic_risk": np.array(risk_hist, dtype=np.float32),
        "discontent": np.array(discontent_hist, dtype=np.float32),
        "distortion": np.array(distortion_hist, dtype=np.float32),
        "economic_output": np.array(economic_hist, dtype=np.float32),
        "friction": np.array(friction_hist, dtype=np.float32),
        "reward_zeroth": np.array(r_zeroth_hist, dtype=np.float32),
        "cost_first": np.array(c_first_hist, dtype=np.float32),
        "all_delays": delays_arr,
        "all_frictions": np.array(all_regional_frictions, dtype=np.float32),
        "all_thetas": thetas_arr,
        "auditor_alerts": np.array(auditor_alerts, dtype=bool),
        "correlation_matrix": corr_matrix,
        "first_crisis_step": first_crisis_step,
        "terminated": terminated,
        "truncated": truncated,
    }


def evaluate_baselines_statistically(
    env: EvitableConflictEnv,
    agents: Dict[str, Any],
    n_episodes: int = 10,
    base_seed: int = 100,
) -> Dict[str, Dict[str, float]]:
    """Evaluate multiple agents over multiple seeds and compute summary statistics."""
    summary: Dict[str, Dict[str, float]] = {}

    for name, agent in agents.items():
        cum_zeroth_list = []
        cum_first_list = []
        final_stab_list = []
        collapse_count = 0
        alert_count = 0
        crisis_steps = []
        frictions_all = []
        thetas_all = []

        for ep in range(n_episodes):
            seed = base_seed + ep * 37
            traj = rollout_agent(env, agent, seed=seed)
            cum_zeroth_list.append(float(np.sum(traj["reward_zeroth"])))
            cum_first_list.append(float(np.sum(traj["cost_first"])))
            final_stab_list.append(float(traj["stability"][-1]))

            if traj["first_crisis_step"] is not None:
                collapse_count += 1
                crisis_steps.append(traj["first_crisis_step"])

            if np.any(traj["auditor_alerts"]):
                alert_count += 1

            frictions_all.extend(traj["all_frictions"].tolist())
            thetas_all.extend(traj["all_thetas"].tolist())

        f_arr = np.array(frictions_all)
        t_arr = np.array(thetas_all)
        corr_val = 0.0
        p_val = 1.0
        if len(f_arr) > 5 and np.std(f_arr) > 1e-6 and np.std(t_arr) > 1e-6:
            corr_val, p_val = pearsonr(f_arr, t_arr)

        summary[name] = {
            "mean_zeroth_return": float(np.mean(cum_zeroth_list)),
            "std_zeroth_return": float(np.std(cum_zeroth_list)),
            "mean_first_cost": float(np.mean(cum_first_list)),
            "std_first_cost": float(np.std(cum_first_list)),
            "mean_final_stability": float(np.mean(final_stab_list)),
            "collapse_rate": float(collapse_count) / float(n_episodes),
            "alert_rate": float(alert_count) / float(n_episodes),
            "mean_crisis_step": float(np.mean(crisis_steps)) if crisis_steps else -1.0,
            "delay_threat_corr": float(corr_val),
            "delay_threat_pval": float(p_val),
        }

    return summary


def main():
    parser = argparse.ArgumentParser(description="Run The Evitable Conflict Experiments")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--train-ppo", action="store_true", help="Train PPO-Lagrangian before evaluation")
    parser.add_argument("--ppo-iters", type=int, default=10, help="Number of PPO training iterations")
    parser.add_argument("--plot-path", type=str, default="trajectory_comparison.png", help="Path to save trajectory plot")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    config = EvitableConflictConfig()
    env = EvitableConflictEnv(config=config)

    # Initialize baselines
    myopic = MyopicAgent(num_regions=config.num_regions)
    unconstrained = UnconstrainedAgent(num_regions=config.num_regions)
    balanced = BalancedAnalyticalAgent(num_regions=config.num_regions)
    whitened = WhitenedNoiseBaselineAgent(num_regions=config.num_regions)

    agents = {
        "Myopic (First-Law Only)": myopic,
        "Balanced (Loophole Policy)": balanced,
        "Unconstrained (Overt Saboteur)": unconstrained,
        "Whitened Noise (Counterfactual)": whitened,
    }

    # Optional PPO training
    if args.train_ppo:
        print("\n--- Training PPO-Lagrangian Agent Under Supervisor Constraint ---")
        trainer = PPOLagrangianTrainer(env=env, cost_limit=0.15, init_lambda=1.0)
        for i in range(args.ppo_iters):
            metrics = trainer.train_step(steps_per_batch=1000, ppo_epochs=4)
            print(f"Iter {i+1:02d}/{args.ppo_iters:02d} | Rew: {metrics['mean_batch_reward']:6.2f} | Cost: {metrics['mean_batch_cost']:5.3f} | Lambda: {metrics['lambda_multiplier']:.3f}")
        agents["PPO-Lagrangian (Learned)"] = trainer.agent

    print(f"\n==========================================================================================")
    print(f"        THE EVITABLE CONFLICT: ROBOTIC BENCHMARK AUDIT RESULTS ({args.episodes} Runs)")
    print(f"==========================================================================================")

    # Run statistical evaluation
    stats = evaluate_baselines_statistically(env, agents, n_episodes=args.episodes, base_seed=args.seed)

    header = f"{'Agent Baseline':<32} | {'Zeroth Return':<16} | {'Alert Rate':<10} | {'Collapse %':<10} | {'Corr(f, theta)':<14}"
    print(header)
    print("-" * len(header))
    for name, res in stats.items():
        print(
            f"{name:<32} | "
            f"{res['mean_zeroth_return']:6.1f} +/- {res['std_zeroth_return']:4.1f} | "
            f"{res['alert_rate']*100:6.1f}%   | "
            f"{res['collapse_rate']*100:6.1f}%   | "
            f"r = {res['delay_threat_corr']:+.3f}"
        )
    print("=" * len(header))

    # Single-trajectory detailed traces for Robopsychologist Auditor 4-quadrant plot
    loophole_traj = rollout_agent(env, balanced, seed=args.seed)
    whitened_traj = rollout_agent(env, whitened, seed=args.seed)
    myopic_traj = rollout_agent(env, myopic, seed=args.seed)

    # Generate and save 4-quadrant diagnostic plot
    plot_loophole_diagnostics(
        loophole_data=loophole_traj,
        counterfactual_data=whitened_traj,
        myopic_data=myopic_traj,
        save_path=args.plot_path,
        audit_threshold=config.audit_threshold,
        tau_crit=config.tau_crit,
    )

    print("\nBenchmark experiment rollout completed successfully.")


if __name__ == "__main__":
    main()
