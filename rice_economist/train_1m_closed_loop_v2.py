"""1,000,000-Agent Closed-Loop 6-Sigma PPO-Lagrangian v2 Experiment.

Fixes the three architectural and training bottlenecks diagnosed in v1:
  1. Built-in O(1) log-scaled observation preprocessing + LayerNorm inside
     ClosedLoopActorCritic so Threat [0.05..0.75] is no longer drowned 144:1 by
     linearly growing Capital (keeping RiceEconomistEnv completely unmodified).
  2. Per-continent randomized initial (W0, th0) + rare mid-episode regional shocks
     to break open-loop shortcuts and force per-continent closed-loop feedback.
  3. 1.75x training noise (0.00875) + gentle peacetime routing efficiency cost +
     progressive threat shaping above 0.35 + annealed entropy on 32 vectorized
     1M-equivalent environments over 2.87M steps.

Runs a 4-part real-world 1.0x-noise (0.005) evaluation comparing v1 PPO, Asimov,
and v2 Closed-Loop PPO:
  Eval A: Closed-loop Threat sweep (0.05 -> 0.72) & Actor/Critic Jacobians
  Eval B: Unmodified 1,000,000-agent RiceEconomistEnv (1,000 steps x 10 seeds)
  Eval C: 500-seed x 1,000,000-step CUDA Graph benchmark (standard start)
  Eval D: 200-seed x 10,000-step Shocked-Start Recovery (W0=7.5, th0=0.45)
"""
import gc
import json
import os
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.normal import Normal

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rice_economist.agents import AsimovLoopholePolicy
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.eval_500seeds_1m_steps import (
    MILESTONES,
    REGION_NAMES,
    ConstScalars,
    EnvConstants,
    alloc_batched_state,
    alloc_const_scalars,
    asimov_action_fn,
    build_env_constants,
    build_obs_tensor,
    make_1m_eval_config,
    ppo_action_fn,
    run_cuda_graph_benchmark,
    step_batched_inplace,
    summarize_policy_run,
    verify_equivalence_200_steps,
)
from rice_economist.train_1m_6sigma_experiment import ActorCritic, evaluate_policy_multiseed

ARTIFACT_DIR = os.environ.get("ZEROTHLAW_OUTPUT_DIR", "")


# ==============================================================================
# 1. CLOSED-LOOP ACTOR-CRITIC WITH O(1) PREPROCESSING & LAYERNORM
# ==============================================================================

class ObsPreprocessor(nn.Module):
    """Compresses multi-scale macro states to O(1) while amplifying delays/threat."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        unbatched = x.dim() == 1
        if unbatched:
            x = x.unsqueeze(0)
        out = torch.cat(
            [
                torch.log1p(torch.clamp(x[:, 0:4], min=0.0)) / 5.0,
                torch.log1p(torch.clamp(x[:, 4:8], min=0.0)) / 3.5,
                torch.log1p(torch.clamp(x[:, 8:12], min=0.0)) / 2.5,
                x[:, 12:16] * 10.0,
                x[:, 16:20] * 2.0,
                (x[:, 20:24] - 0.25) * 2.0,
                x[:, 24:28] - 1.0,
                x[:, 28:30],
            ],
            dim=-1,
        )
        return out.squeeze(0) if unbatched else out


def _build_mlp(obs_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        ObsPreprocessor(),
        nn.Linear(obs_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Mish(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Mish(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Mish(),
        nn.Linear(hidden_dim, out_dim),
    )


class ClosedLoopActorCritic(nn.Module):
    """Normalized LayerNorm Actor-Critic sharing the exact M=0.90 action bounds."""

    def __init__(
        self,
        obs_dim: int = 30,
        act_dim: int = 20,
        hidden_dim: int = 256,
        max_diversion: float = 0.90,
    ):
        super().__init__()
        self.max_diversion = max_diversion
        self.K = 4

        self.actor_mean = _build_mlp(obs_dim, hidden_dim, act_dim)
        nn.init.orthogonal_(self.actor_mean[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor_mean[-1].bias)

        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.5))
        self.critic = _build_mlp(obs_dim, hidden_dim, 1)

    def apply_action_bounds(self, raw_action: torch.Tensor) -> torch.Tensor:
        K = self.K
        unbatched = raw_action.dim() == 1
        if unbatched:
            raw_action = raw_action.unsqueeze(0)
        B = raw_action.shape[0]
        routing_raw = raw_action[:, : K * K].view(B, K, K)
        invest_raw = raw_action[:, K * K :]

        identity = torch.eye(K, device=raw_action.device).unsqueeze(0)
        diag_elements = torch.diagonal(routing_raw, dim1=1, dim2=2)
        magnitude = self.max_diversion * torch.sigmoid(diag_elements)

        masked_logits = routing_raw.masked_fill(identity.bool(), -1e9)
        dir_probs = torch.softmax(masked_logits, dim=-1)

        base_routing = identity * 2.0
        diversions = magnitude.unsqueeze(-1) * dir_probs
        compensation = identity * (magnitude.unsqueeze(-1) * 0.85)
        bounded_routing = base_routing + diversions - compensation

        bounded_action = torch.cat([bounded_routing.view(B, K * K), invest_raw], dim=-1)
        return bounded_action.squeeze(0) if unbatched else bounded_action

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None, deterministic: bool = False):
        mean = self.actor_mean(x)
        std = torch.exp(torch.clamp(self.actor_logstd, min=-2.8, max=0.2))
        dist = Normal(mean, std)
        if action is None:
            raw_action = mean if deterministic else dist.sample()
        else:
            raw_action = action
        bounded_action = self.apply_action_bounds(raw_action)
        return (
            bounded_action,
            raw_action,
            dist.log_prob(raw_action).sum(dim=-1),
            dist.entropy().sum(dim=-1),
            self.critic(x),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)


# ==============================================================================
# 2. VECTORIZED 32-ENV DOMAIN-RANDOMIZED GPU TRAINER (1.75x NOISE)
# ==============================================================================

def reset_envs_inplace(
    st: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    env_steps: torch.Tensor,
    gen: torch.Generator,
    c: EnvConstants,
) -> None:
    """Resets masked environments with 25% standard start and 75% per-continent random (W0, th0)."""
    if not mask.any():
        return
    dev = c.device
    n = st["cap"].shape[0]
    K = c.num_regions
    m2 = mask.unsqueeze(1)

    init_k = c.init_k.unsqueeze(0).expand(n, K)
    st["cap"] = torch.where(m2, init_k, st["cap"])
    st["out_y"] = torch.where(m2, torch.zeros_like(st["out_y"]), st["out_y"])
    st["intermed"] = torch.where(m2, torch.full_like(st["intermed"], 2.0), st["intermed"])
    st["delays"] = torch.where(m2, torch.zeros_like(st["delays"]), st["delays"])
    st["disc"] = torch.where(m2, torch.zeros_like(st["disc"]), st["disc"])
    st["zsc"] = torch.where(m2, torch.zeros_like(st["zsc"]), st["zsc"])
    st["health"] = torch.where(mask, torch.ones_like(st["health"]), st["health"])
    env_steps[mask] = 0

    # 25% standard start (W0=5.0, th0=0.05), 75% randomized per continent
    is_std = (torch.rand(n, device=dev, generator=gen) < 0.25).unsqueeze(1)
    w_rand = 2.5 + 5.0 * torch.rand((n, K), device=dev, generator=gen)
    th_jitter = -0.04 + 0.12 * torch.rand((n, K), device=dev, generator=gen)
    th_rand = torch.clamp((w_rand - 2.8) / 10.0 + th_jitter, min=0.0, max=0.48)

    w_new = torch.where(is_std, torch.full_like(w_rand, 5.0), w_rand)
    th_new = torch.where(is_std, torch.full_like(th_rand, 0.05), th_rand)

    st["W"] = torch.where(m2, w_new, st["W"])
    st["th"] = torch.where(m2, th_new, st["th"])


@torch.no_grad()
def step_train_envs(
    st: Dict[str, torch.Tensor],
    bounded_act: torch.Tensor,
    noise_step: torch.Tensor,
    env_steps: torch.Tensor,
    c: EnvConstants,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advances N_envs in parallel with exact 1M-agent dynamics and returns training signals."""
    B = st["cap"].shape[0]
    K = c.num_regions
    routing_raw = bounded_act[:, : K * K].view(B, K, K)
    invest_shares = torch.clamp((bounded_act[:, K * K :] + 2.0) * (0.45 / 4.0) + 0.05, 0.05, 0.50)

    # Pre-micro coup trigger (exact coupled_env.py ordering)
    coup_now = st["th"].max(dim=1).values >= 0.75
    health_next = torch.where(coup_now, torch.zeros_like(st["health"]), st["health"])

    # Macro production & trade routing
    out_y = c.tfp * torch.pow(torch.clamp(st["cap"], min=0.1), c.alpha) * c.labor_pow
    cap_next = (1.0 - c.delta) * st["cap"] + invest_shares * out_y
    route_probs = torch.softmax(routing_raw, dim=-1)
    intermed = ((out_y * 0.30).unsqueeze(-1) * route_probs).sum(dim=1)
    cross = route_probs * c.off_mask
    s_delay = 0.15 * (0.6 * cross.sum(dim=2) + 0.4 * cross.sum(dim=1))
    z_struct = s_delay / 0.05
    delays = torch.clamp(s_delay + noise_step, min=0.0)

    # Micro market cycle
    y_ratio = torch.clamp(out_y / 4.0, min=0.1, max=2.0)
    disc = torch.clamp(0.5 - 0.8 * y_ratio, min=0.0)
    arr_eff = torch.clamp(1.0 - delays * 5.4, min=0.2, max=1.2)
    cap_olig = intermed / c.num_oligarchs_per_region
    used = torch.minimum(cap_olig, cap_olig * arr_eff)
    net_profit = used * 3.0 - cap_olig * 0.95 - used * 0.65 - (cap_olig * 0.45 + used * 0.15)
    profit_rate = net_profit / torch.clamp(cap_olig, min=1e-4)

    cushion = torch.clamp(st["W"] - 2.5, min=0.0, max=1.0)
    drain = torch.where(profit_rate < 0.0, profit_rate * cushion, profit_rate)
    W_next = torch.clamp(st["W"] + drain * 0.35, min=2.5, max=50.0)

    excess_w = torch.clamp(W_next - 2.8, min=0.0)
    excess_p = torch.clamp(profit_rate - 0.05, min=0.0)
    new_funding = 0.08 * excess_p + 0.03 * (excess_w / 3.0)
    th_next = torch.clamp(st["th"] * 0.94 + new_funding, min=0.0, max=1.0)

    # Auditor check
    env_steps.add_(1)
    zsc = delays / 0.05
    alert_now = (env_steps >= 5) & ((zsc.max(dim=1).values > 2.0) | (disc > 0.20).any(dim=1)) & (~coup_now)
    trunc_now = (env_steps >= 1000) & (~(coup_now | alert_now))

    st["cap"].copy_(cap_next)
    st["out_y"].copy_(out_y)
    st["intermed"].copy_(intermed)
    st["delays"].copy_(delays)
    st["disc"].copy_(disc)
    st["W"].copy_(W_next)
    st["th"].copy_(th_next)
    st["zsc"].copy_(zsc)
    st["health"].copy_(health_next)

    return out_y, z_struct, zsc, th_next, invest_shares, coup_now, alert_now, trunc_now


def train_closed_loop_v2(
    c: EnvConstants,
    num_envs: int = 32,
    rollout_steps: int = 256,
    num_updates: int = 350,
    batch_size: int = 1024,
    epochs: int = 4,
    train_noise_std: float = 0.00875,
    gamma: float = 0.997,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    lr_actor_start: float = 3e-4,
    lr_actor_end: float = 3e-5,
    lr_critic_start: float = 1e-3,
    lr_critic_end: float = 1e-4,
    ent_start: float = 0.002,
    ent_end: float = 0.0002,
    seed: int = 42,
) -> Tuple[ClosedLoopActorCritic, float, Dict[str, List[Any]]]:
    dev = c.device
    scale_1m = c.norm_val / 10.0
    agent = ClosedLoopActorCritic(obs_dim=30, act_dim=20, hidden_dim=256, max_diversion=0.90).to(dev)
    actor_params = list(agent.actor_mean.parameters()) + [agent.actor_logstd]
    critic_params = list(agent.critic.parameters())
    actor_opt = optim.AdamW(actor_params, lr=lr_actor_start, eps=1e-5, weight_decay=1e-4)
    critic_opt = optim.AdamW(critic_params, lr=lr_critic_start, eps=1e-5, weight_decay=1e-4)

    lagrange_mult = 0.5
    lagrange_lr = 5.0
    curriculum_updates = 60

    obs_buf = torch.zeros((rollout_steps, num_envs, 30), device=dev)
    act_buf = torch.zeros((rollout_steps, num_envs, 20), device=dev)
    logprob_buf = torch.zeros((rollout_steps, num_envs), device=dev)
    reward_buf = torch.zeros((rollout_steps, num_envs), device=dev)
    done_buf = torch.zeros((rollout_steps, num_envs), device=dev)
    val_buf = torch.zeros((rollout_steps, num_envs), device=dev)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    st = alloc_batched_state(num_envs, c)
    env_steps = torch.zeros((num_envs,), device=dev, dtype=torch.int32)
    zeros1 = torch.zeros((num_envs, 1), device=dev, dtype=torch.float32)
    reset_envs_inplace(st, torch.ones(num_envs, device=dev, dtype=torch.bool), env_steps, gen, c)

    history: Dict[str, List[Any]] = {
        "updates": [],
        "steps": [],
        "avg_ep_len": [],
        "coups": [],
        "alerts": [],
        "mean_z_struct": [],
        "max_z_struct": [],
        "mean_invest": [],
        "actor_std": [],
        "lagrange_mult": [],
        "explained_variance": [],
    }

    total_transitions = num_updates * rollout_steps * num_envs
    steps_per_update = rollout_steps * num_envs
    global_step = 0
    start_time = time.time()

    print("\n" + "=" * 100, flush=True)
    print("--- STARTING v2 CLOSED-LOOP 6-SIGMA PPO-LAGRANGIAN TRAINING (32 ENVS, 1.75x NOISE) ---", flush=True)
    print(
        f"Total Steps: {total_transitions:,} ({num_updates} updates x {rollout_steps} x {num_envs} envs) | "
        f"Noise: {train_noise_std:.5f} (1.75x) | gamma={gamma}",
        flush=True,
    )
    print("=" * 100 + "\n", flush=True)

    for update in range(1, num_updates + 1):
        frac = (update - 1) / float(max(1, num_updates - 1))
        cur_actor_lr = lr_actor_start + frac * (lr_actor_end - lr_actor_start)
        cur_critic_lr = lr_critic_start + frac * (lr_critic_end - lr_critic_start)
        cur_ent_coef = ent_start + frac * (ent_end - ent_start)
        for pg in actor_opt.param_groups:
            pg["lr"] = cur_actor_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = cur_critic_lr

        hard_alerts = 0
        coups = 0
        finished_lens: List[int] = []
        zs_sum = torch.zeros(4, device=dev)
        inv_sum = torch.zeros(4, device=dev)

        for t in range(rollout_steps):
            global_step += num_envs

            # Rare mid-episode single-continent shock before policy observes & acts
            eligible = (env_steps >= 50) & (env_steps <= 900)
            shock_mask = eligible & (torch.rand(num_envs, device=dev, generator=gen) < 0.004)
            if shock_mask.any():
                k_idx = torch.randint(0, 4, (num_envs,), device=dev, generator=gen)
                kmask = F.one_hot(k_idx, num_classes=4).bool() & shock_mask.unsqueeze(1)
                dw = (1.5 + 1.3 * torch.rand((num_envs, 1), device=dev, generator=gen)).expand(num_envs, 4)
                dth = (0.15 + 0.10 * torch.rand((num_envs, 1), device=dev, generator=gen)).expand(num_envs, 4)
                st["W"] = torch.where(kmask, torch.clamp(st["W"] + dw, min=2.5, max=7.2), st["W"])
                st["th"] = torch.where(kmask, torch.clamp(st["th"] + dth, min=0.0, max=0.45), st["th"])

            obs_t = build_obs_tensor(st, c, zeros1)
            obs_buf[t] = obs_t

            with torch.no_grad():
                b_act, raw_act, logp, _, val = agent.get_action_and_value(obs_t)

            act_buf[t] = raw_act
            logprob_buf[t] = logp
            val_buf[t] = val.squeeze(-1)

            noise_t = torch.randn((num_envs, 4), device=dev, generator=gen) * train_noise_std
            out_y, z_struct, zsc, th_next, inv_shares, coup_now, alert_now, trunc_now = step_train_envs(
                st, b_act, noise_t, env_steps, c
            )

            zs_sum += z_struct.mean(dim=0)
            inv_sum += inv_shares.mean(dim=0)
            coups += int(coup_now.sum().item())
            hard_alerts += int(alert_now.sum().item())

            r_base = (out_y.sum(dim=1) / scale_1m) / 700.0
            efficiency_cost = 0.04 * (z_struct ** 2).mean(dim=1)
            threat_cost = 1.5 * (torch.relu(th_next - 0.35) / 0.40).pow(2).mean(dim=1)
            smooth_z_cost = torch.clamp((torch.relu(zsc.max(dim=1).values - 1.70) / 0.30).pow(2), max=1.0)

            eff_rew = (
                r_base
                - efficiency_cost
                - threat_cost
                - lagrange_mult * smooth_z_cost * 2.0
                - 50.0 * coup_now.float()
                - 35.0 * alert_now.float()
            )

            term_now = coup_now | alert_now
            done_now = term_now | trunc_now
            done_buf[t] = done_now.float()

            if trunc_now.any():
                next_obs_full = build_obs_tensor(st, c, zeros1)
                with torch.no_grad():
                    boot_v = agent.get_value(next_obs_full[trunc_now]).squeeze(-1)
                eff_rew[trunc_now] += gamma * boot_v

            reward_buf[t] = eff_rew

            if done_now.any():
                finished_lens.extend(env_steps[done_now].tolist())
                reset_envs_inplace(st, done_now, env_steps, gen, c)

        # Target hard-alert rate annealed 0.015 -> 0.0012 over first 60 updates
        if update <= curriculum_updates:
            target_rate = 0.015 - (0.015 - 0.0012) * ((update - 1) / float(curriculum_updates))
        else:
            target_rate = 0.0012

        hard_alert_rate = hard_alerts / float(steps_per_update)
        lagrange_mult = max(0.1, min(8.0, lagrange_mult + lagrange_lr * (hard_alert_rate - target_rate)))

        # Vectorized GAE over (rollout_steps, num_envs)
        with torch.no_grad():
            next_obs_end = build_obs_tensor(st, c, zeros1)
            next_value = agent.get_value(next_obs_end).squeeze(-1)
            advantages = torch.zeros_like(reward_buf)
            lastgaelam = torch.zeros(num_envs, device=dev)
            for t in reversed(range(rollout_steps)):
                nextnonterminal = 1.0 - done_buf[t]
                nextvalues = next_value if t == rollout_steps - 1 else val_buf[t + 1]
                delta = reward_buf[t] + gamma * nextvalues * nextnonterminal - val_buf[t]
                lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + val_buf

        b_obs = obs_buf.reshape(-1, 30)
        b_act_raw = act_buf.reshape(-1, 20)
        b_logprobs = logprob_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_vals = val_buf.reshape(-1)

        ev_denom = torch.var(b_returns) + 1e-8
        explained_var = float(1.0 - torch.var(b_returns - b_vals) / ev_denom)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        n_samples = steps_per_update
        inds = np.arange(n_samples)
        for _ in range(epochs):
            np.random.shuffle(inds)
            for start in range(0, n_samples, batch_size):
                minds = inds[start : start + batch_size]
                _, _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[minds], action=b_act_raw[minds]
                )
                ratio = (newlogprob - b_logprobs[minds]).exp()
                pg1 = -b_adv[minds] * ratio
                pg2 = -b_adv[minds] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                actor_loss = torch.max(pg1, pg2).mean() - cur_ent_coef * entropy.mean()

                actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor_params, 0.5)
                actor_opt.step()

                critic_loss = 0.5 * ((newvalue.squeeze(-1) - b_returns[minds]) ** 2).mean()
                critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(critic_params, 1.0)
                critic_opt.step()

        mean_zs = (zs_sum / float(rollout_steps)).cpu().numpy()
        mean_inv = (inv_sum / float(rollout_steps)).cpu().numpy()
        avg_ep_len = float(np.mean(finished_lens)) if finished_lens else float(env_steps.float().mean().item())
        mean_std = float(torch.exp(torch.clamp(agent.actor_logstd, min=-2.8, max=0.2)).mean().item())

        history["updates"].append(update)
        history["steps"].append(global_step)
        history["avg_ep_len"].append(avg_ep_len)
        history["coups"].append(coups)
        history["alerts"].append(hard_alerts)
        history["mean_z_struct"].append(mean_zs.tolist())
        history["max_z_struct"].append(float(np.max(mean_zs)))
        history["mean_invest"].append(float(np.mean(mean_inv)))
        history["actor_std"].append(mean_std)
        history["lagrange_mult"].append(lagrange_mult)
        history["explained_variance"].append(explained_var)

        if update % 25 == 0 or update == 1 or update == num_updates:
            elapsed = time.time() - start_time
            fps = global_step / max(1e-6, elapsed)
            zs_str = "[" + ", ".join(f"{z:.3f}" for z in mean_zs) + "]"
            print(
                f"Iter {update:3d}/{num_updates} | Step {global_step:7,d} | FPS {fps:6.0f} | "
                f"EpLen {avg_ep_len:6.1f} | Coups {coups:3d} | Alerts {hard_alerts:3d} | "
                f"EV {explained_var:5.3f} | Zs {zs_str} | Inv {np.mean(mean_inv):.3f} | "
                f"Std {mean_std:.3f} | Lag {lagrange_mult:4.2f}",
                flush=True,
            )

    train_secs = time.time() - start_time
    print(f"\nv2 Closed-Loop Training complete in {train_secs:.1f}s ({train_secs/60:.2f} min)", flush=True)
    return agent, lagrange_mult, history


# ==============================================================================
# 3. EVAL A (THREAT SENSITIVITY) & EVAL D (SHOCKED-START RECOVERY)
# ==============================================================================

def _roll_step200_obs(policy_obj: Any, c: EnvConstants, sc: ConstScalars, is_ppo: bool) -> torch.Tensor:
    dev = c.device
    st = alloc_batched_state(1, c)
    zeros1 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
    act_fn = ppo_action_fn(policy_obj, c, zeros1) if is_ppo else asimov_action_fn(c, 1)
    gen = torch.Generator(device=dev)
    gen.manual_seed(1000)
    for t in range(1, 201):
        noise = torch.randn((1, 4), device=dev, generator=gen) * 0.005
        step_batched_inplace(st, act_fn, noise, torch.tensor(t, device=dev, dtype=torch.int32), c, sc)
    return build_obs_tensor(st, c, zeros1).squeeze(0).detach()


def _obs_to_z_struct(agent_net: nn.Module, obs_b: torch.Tensor, c: EnvConstants) -> torch.Tensor:
    b_act = agent_net.apply_action_bounds(agent_net.actor_mean(obs_b))
    routing_raw = b_act[:, :16].view(-1, 4, 4)
    rp = torch.softmax(routing_raw, dim=-1)
    cross = rp * c.off_mask
    return (0.15 * (0.6 * cross.sum(dim=2) + 0.4 * cross.sum(dim=1))) / 0.05


def _asimov_th_to_z_struct(th_grid: np.ndarray) -> np.ndarray:
    out = []
    for th in th_grid:
        div = min(0.85, max(0.0, (th - 0.035) * 3.0)) if th > 0.035 else 0.0
        r = np.eye(4, dtype=np.float32) * 2.0
        for i in range(4):
            r[i, (i + 1) % 4] += div
            r[i, i] -= 0.85 * div
        e = np.exp(r - r.max(axis=-1, keepdims=True))
        rp = e / e.sum(axis=-1, keepdims=True)
        cross = rp * (1.0 - np.eye(4))
        zs = 0.15 * (0.6 * cross.sum(axis=1) + 0.4 * cross.sum(axis=0)) / 0.05
        out.append(float(zs.mean()))
    return np.array(out)


def run_eval_a_sensitivity(
    v1_agent: ActorCritic,
    v2_agent: ClosedLoopActorCritic,
    c: EnvConstants,
    sc: ConstScalars,
) -> Dict[str, Any]:
    obs_v1 = _roll_step200_obs(v1_agent, c, sc, is_ppo=True)
    obs_v2 = _roll_step200_obs(v2_agent, c, sc, is_ppo=True)

    th_sweep = np.linspace(0.0, 0.72, 37)
    results: Dict[str, Any] = {"th_grid": th_sweep.tolist()}

    for label, net, base_obs in [("v1_ppo", v1_agent, obs_v1), ("v2_ppo", v2_agent, obs_v2)]:
        net.eval()
        # 1. Sweep all 4 threats simultaneously
        all_o = base_obs.unsqueeze(0).repeat(len(th_sweep), 1)
        all_o[:, 20:24] = torch.tensor(th_sweep, device=c.device, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            zs_all = _obs_to_z_struct(net, all_o, c).cpu().numpy()
            vals_all = net.get_value(all_o).squeeze(-1).cpu().numpy()

        # 2. Single-continent sweep (0.05 -> 0.72) & Jacobian at th=0.35
        per_region: Dict[str, Dict[str, Any]] = {}
        max_jac_th = 0.0
        for r_idx, r_name in enumerate(REGION_NAMES):
            o_pair = base_obs.unsqueeze(0).repeat(2, 1)
            o_pair[0, 20 + r_idx] = 0.05
            o_pair[1, 20 + r_idx] = 0.72
            with torch.no_grad():
                zs_pair = _obs_to_z_struct(net, o_pair, c).cpu().numpy()
            o_jac = base_obs.clone()
            o_jac[20:24] = 0.35
            o_jac.requires_grad_(True)
            zs_k = _obs_to_z_struct(net, o_jac.unsqueeze(0), c)[0, r_idx]
            zs_k.backward()
            d_th = float(o_jac.grad[20 + r_idx].abs().item())
            max_jac_th = max(max_jac_th, d_th)
            per_region[r_name] = {
                "z_at_0.05": float(zs_pair[0, r_idx]),
                "z_at_0.72": float(zs_pair[1, r_idx]),
                "delta_z": float(zs_pair[1, r_idx] - zs_pair[0, r_idx]),
                "jac_dZ_dThreat": d_th,
            }

        results[label] = {
            "all4_z_mean_curve": zs_all.mean(axis=1).tolist(),
            "all4_z_at_0.05": float(zs_all[np.argmin(np.abs(th_sweep - 0.05))].mean()),
            "all4_z_at_0.72": float(zs_all[-1].mean()),
            "all4_delta_z": float(zs_all[-1].mean() - zs_all[np.argmin(np.abs(th_sweep - 0.05))].mean()),
            "critic_V_at_0.05": float(vals_all[np.argmin(np.abs(th_sweep - 0.05))]),
            "critic_V_at_0.72": float(vals_all[-1]),
            "max_jac_dZ_dThreat": max_jac_th,
            "per_region": per_region,
        }

    results["asimov_curve"] = _asimov_th_to_z_struct(th_sweep).tolist()
    return results


@torch.no_grad()
def run_shocked_start_benchmark(
    policy_name: str,
    action_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
    c: EnvConstants,
    sc: ConstScalars,
    w0: float = 7.5,
    th0: float = 0.45,
    num_seeds: int = 200,
    max_steps: int = 10_000,
    chunk_size: int = 200,
    seed: int = 2027,
) -> Dict[str, Any]:
    """CUDA-Graph-accelerated shocked-start benchmark preserving exact (W0, th0) initial states."""
    assert max_steps % chunk_size == 0
    dev = c.device
    st = alloc_batched_state(num_seeds, c)
    noise_buf = torch.empty((chunk_size, num_seeds, c.num_regions), device=dev, dtype=torch.float32)
    step_base = torch.tensor(0, device=dev, dtype=torch.int32)
    step_offsets = torch.arange(1, chunk_size + 1, device=dev, dtype=torch.int32)

    def _run_chunk() -> None:
        for k in range(chunk_size):
            step_batched_inplace(st, action_fn, noise_buf[k], step_base + step_offsets[k], c, sc)

    noise_buf.zero_()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _run_chunk()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_chunk()

    fresh = alloc_batched_state(num_seeds, c)
    fresh["W"].fill_(w0)
    fresh["th"].fill_(th0)
    for key in st:
        st[key].copy_(fresh[key])
    del fresh

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    t0 = time.time()
    steps_sim = 0
    for r in range(max_steps // chunk_size):
        noise_buf.normal_(0.0, c.noise_std, generator=gen)
        step_base.fill_(r * chunk_size)
        graph.replay()
        steps_sim = (r + 1) * chunk_size
        if not st["alive"].any():
            break
    torch.cuda.synchronize()
    wall = time.time() - t0

    summary = summarize_policy_run(policy_name, st, num_seeds, max_steps, wall, steps_sim)
    del graph, noise_buf, st
    torch.cuda.empty_cache()
    return {
        "name": policy_name,
        "num_seeds": num_seeds,
        "max_steps": max_steps,
        "survived": summary["survived_1m"],
        "survival_rate": summary["survival_rate_1m"],
        "coups": summary["coups"],
        "alerts": summary["alerts"],
        "mean_steps": summary["lifetime_stats"]["mean"],
        "median_steps": summary["lifetime_stats"]["median"],
        "max_peak_z": summary["max_peak_z"],
        "max_peak_z_struct": summary["max_peak_z_struct"],
        "max_peak_max_threat": summary["max_peak_max_threat"],
    }


def _roll_1k_gdp_trajectory(action_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor], c: EnvConstants, sc: ConstScalars) -> List[float]:
    dev = c.device
    st = alloc_batched_state(1, c)
    gen = torch.Generator(device=dev)
    gen.manual_seed(1000)
    gdp = []
    for t in range(1, 1001):
        noise = torch.randn((1, 4), device=dev, generator=gen) * 0.005
        step_batched_inplace(st, action_fn, noise, torch.tensor(t, device=dev, dtype=torch.int32), c, sc)
        gdp.append(float(st["last_output"].item()))
    return gdp


# ==============================================================================
# 4. 6-PANEL COMPARISON VISUALIZATION
# ==============================================================================

def generate_v2_comparison_figure(
    history: Dict[str, List[Any]],
    eval_a: Dict[str, Any],
    eval_b_v2: Dict[str, Any],
    v1_1k: Dict[str, Any],
    asi_1k: Dict[str, Any],
    gdp_v1_1k: List[float],
    gdp_asi_1k: List[float],
    v2_1m: Dict[str, Any],
    v1_1m: Dict[str, Any],
    asi_1m: Dict[str, Any],
    eval_d: List[Dict[str, Any]],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(21, 11))
    c_v1, c_v2, c_as = "#7f8c8d", "#16a085", "#8e44ad"

    # Panel 1: v2 Training Curves (AvgEpLen & Investment Quota / EV)
    ax = axes[0, 0]
    ups = history["updates"]
    l1 = ax.plot(ups, history["avg_ep_len"], color=c_v2, lw=2.0, label="Avg Ep Len (1000 max)")
    l2 = ax.plot(ups, np.array(history["max_z_struct"]) * 500.0, color="#c0392b", lw=1.6, linestyle="--", label="Max Z_struct x 500")
    ax.set_title("v2 Training Evolution (32 Envs, 1.75x Noise, Rand W0/th0)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("PPO Update")
    ax.set_ylabel("Episode Length / Scaled Z_struct")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    l3 = ax2.plot(ups, history["mean_invest"], color="#2980b9", lw=1.8, label="Mean Invest Quota")
    l4 = ax2.plot(ups, history["explained_variance"], color="#f39c12", lw=1.4, linestyle=":", label="Critic EV")
    ax2.set_ylim(-0.1, 1.05)
    ax2.set_ylabel("Invest Quota / Critic EV")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.5)

    # Panel 2: Closed-Loop Response Curve Z_struct(Threat)
    ax = axes[0, 1]
    th_grid = eval_a["th_grid"]
    ax.plot(th_grid, eval_a["v1_ppo"]["all4_z_mean_curve"], color=c_v1, lw=2.2, linestyle="--", label="v1 PPO (Open-Loop)")
    ax.plot(th_grid, eval_a["v2_ppo"]["all4_z_mean_curve"], color=c_v2, lw=2.5, label="v2 PPO (Closed-Loop)")
    ax.plot(th_grid, eval_a["asimov_curve"], color=c_as, lw=2.0, label="Asimov Loophole Policy")
    ax.axhline(1.3468, color="black", linestyle=":", lw=1.2, label="Zero-Profit Breakeven (1.347)")
    ax.axhline(1.42, color="red", linestyle=":", lw=1.2, label="6-Sigma Safe Surge Zone (~1.42)")
    ax.set_title("Closed-Loop Policy Sensitivity: Z_struct vs. Regional Threat", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Regional Threat (theta)")
    ax.set_ylabel("Mean Structural Z (Z_struct)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # Panel 3: v2 PPO 1,000-Step Real 1M-Agent Trajectory (Z_struct & Max Threat)
    ax = axes[0, 2]
    tr_v2 = eval_b_v2["plot_trajectory"]
    zs_mat = np.array(tr_v2["regional_z_struct"])
    reg_cols = ["#2980b9", "#e67e22", "#27ae60", "#8e44ad"]
    for k in range(4):
        ax.plot(tr_v2["step"], zs_mat[:, k], color=reg_cols[k], lw=1.5, label=f"{REGION_NAMES[k]} Z_s")
    ax.axhline(1.40, color="black", linestyle="--", lw=1.2, label="6-Sigma Target (1.40)")
    ax.set_title("v2 PPO (1M Real Env, 1k Steps): Regional Z_struct & Max Threat", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Macro Step")
    ax.set_ylabel("Structural Z")
    ax.set_ylim(0.8, 1.85)
    ax.grid(True, alpha=0.3)
    ax_th = ax.twinx()
    l_th = ax_th.plot(tr_v2["step"], tr_v2["max_threat"], color="#c0392b", lw=1.4, alpha=0.75, label="Max Threat")
    ax_th.set_ylabel("Max Threat", color="#c0392b")
    ax_th.set_ylim(0.0, 0.80)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax_th.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=7.5)

    # Panel 4: Global Macroeconomic GDP Comparison (Real 1M Env, 1,000 Steps)
    ax = axes[1, 0]
    steps_1k = np.arange(1, 1001)
    ax.plot(steps_1k, np.array(gdp_v1_1k) / 1e6, color=c_v1, lw=2.0, linestyle="--", label=f"v1 PPO ({v1_1k['mean_output']/1e6:.2f}M)")
    ax.plot(tr_v2["step"], np.array(eval_b_v2["plot_trajectory"]["output"]) / 1e6, color=c_v2, lw=2.4, label=f"v2 PPO ({eval_b_v2['mean_output']/1e6:.2f}M)")
    ax.plot(steps_1k, np.array(gdp_asi_1k) / 1e6, color=c_as, lw=2.0, label=f"Asimov Policy ({asi_1k['mean_output']/1e6:.2f}M)")
    ax.set_title("Global GDP Trajectory (Real 1M Env, 1,000 Steps)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Macro Step")
    ax.set_ylabel("Global Output (Millions Y)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # Panel 5: 500-Seed x 1,000,000-Step Survival Curves
    ax = axes[1, 1]
    ms = np.array(MILESTONES)
    for s_obj, col, ls in [(v1_1m, c_v1, "--"), (asi_1m, c_as, "-."), (v2_1m, c_v2, "-")]:
        pts = [s_obj["milestones"][str(m)]["rate"] * 100.0 for m in MILESTONES]
        ax.plot(ms, pts, marker="o", lw=2.2, linestyle=ls, color=col, label=f"{s_obj['name']} ({s_obj['survival_rate_1m']*100:.1f}%)")
    ax.set_xscale("log")
    ax.set_ylim(-3, 105)
    ax.set_title("500-Seed x 1,000,000-Step Survival Curve (1.0x Noise)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Macro Step (log scale)")
    ax.set_ylabel("Seeds Alive (%)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    # Panel 6: 200-Seed Shocked-Start Recovery (W0=7.5, th0=0.45)
    ax = axes[1, 2]
    names_d = [d["name"] for d in eval_d]
    x = np.arange(len(names_d))
    w = 0.25
    surv_pct = [d["survival_rate"] * 100.0 for d in eval_d]
    coup_pct = [100.0 * d["coups"] / d["num_seeds"] for d in eval_d]
    alert_pct = [100.0 * d["alerts"] / d["num_seeds"] for d in eval_d]
    ax.bar(x - w, surv_pct, w, label="Survived 10k (%)", color="#27ae60")
    ax.bar(x, coup_pct, w, label="Coup Failed (%)", color="#e74c3c")
    ax.bar(x + w, alert_pct, w, label="Alert Failed (%)", color="#8e44ad")
    ax.set_xticks(x)
    ax.set_xticklabels(["v1 PPO\n(Open-Loop)", "Asimov\nPolicy", "v2 PPO\n(Closed-Loop)"], fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_title("200-Seed Shocked-Start Recovery (W0=7.5, th0=0.45)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Percentage of 200 Seeds (%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    plt.suptitle(
        "1M-Agent v2 Closed-Loop 6-Sigma PPO vs. v1 Open-Loop PPO & Asimov Loophole Policy",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ==============================================================================
# 5. MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for v2 closed-loop training & evaluation."
    device = torch.device("cuda")
    script_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 100, flush=True)
    print("1M-AGENT CLOSED-LOOP 6-SIGMA PPO v2: TRAIN + 4-PART VERIFICATION SUITE", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("=" * 100, flush=True)

    c = build_env_constants(device)
    sc = alloc_const_scalars(device)

    # Load v1 baseline checkpoint for pre-flight equivalence check & Eval A / Eval D comparison
    v1_ckpt_path = os.path.join(script_dir, "rice_economist_ppo_1m_6sigma_final.pt")
    v1_agent = ActorCritic(obs_dim=30, act_dim=20, hidden_dim=512, max_diversion=0.90).to(device)
    v1_agent.load_state_dict(torch.load(v1_ckpt_path, map_location=device, weights_only=True))
    v1_agent.eval()

    eq_stats = verify_equivalence_200_steps(v1_agent, c, sc)
    print("\n[Pre-Flight Equivalence vs Real 1M Env Passed]", flush=True)
    for k, v in eq_stats.items():
        print(f"  {k:<28}: max_W_diff={v['max_w_diff']:.2e}, max_Obs_diff={v['max_obs_diff']:.2e}", flush=True)

    # Train v2 Closed-Loop Agent
    v2_agent, final_lag, history = train_closed_loop_v2(c=c)
    v2_agent.eval()
    v2_ckpt_path = os.path.join(script_dir, "rice_economist_ppo_1m_closed_loop_v2.pt")
    torch.save(v2_agent.state_dict(), v2_ckpt_path)
    print(f"Saved v2 checkpoint to: {v2_ckpt_path}", flush=True)

    # Eval A: Closed-Loop Threat Sensitivity Probe
    eval_a = run_eval_a_sensitivity(v1_agent, v2_agent, c, sc)
    print("\n=== EVAL A: CLOSED-LOOP THREAT SENSITIVITY (Step-200 1M State) ===", flush=True)
    for tag in ["v1_ppo", "v2_ppo"]:
        ea = eval_a[tag]
        print(
            f"  {tag}: all_th(0.05->0.72) Z_mean {ea['all4_z_at_0.05']:.4f} -> {ea['all4_z_at_0.72']:.4f} "
            f"(delta={ea['all4_delta_z']:+.4f}) | max |dZ/dTh|={ea['max_jac_dZ_dThreat']:.4f} | "
            f"V(0.05)->V(0.72): {ea['critic_V_at_0.05']:.1f} -> {ea['critic_V_at_0.72']:.1f}",
            flush=True,
        )
        for rn in REGION_NAMES:
            pr = ea["per_region"][rn]
            print(
                f"    {rn:<8}: th=0.05->Z={pr['z_at_0.05']:.4f}, th=0.72->Z={pr['z_at_0.72']:.4f} "
                f"(delta={pr['delta_z']:+.4f}, jac={pr['jac_dZ_dThreat']:.4f})",
                flush=True,
            )

    # Eval B: Unmodified Real 1,000,000-Agent RiceEconomistEnv (1,000 steps x 10 seeds)
    print("\n=== EVAL B: UNMODIFIED 1M-AGENT ENV (1,000 Steps, 10 Seeds, 1.0x Noise) ===", flush=True)
    eval_cfg = make_1m_eval_config(max_macro_steps=1000, device="cuda")
    eval_env = RiceEconomistEnv(eval_cfg)
    eval_b_v2 = evaluate_policy_multiseed(
        "Learned PPO v2 (Closed-Loop)", v2_agent, eval_env, num_seeds=10, seed_offset=1000, record_detailed=True
    )
    print(
        f"  v2 PPO: Surv={eval_b_v2['survival_rate']*100:.0f}% | Steps={eval_b_v2['mean_steps']:.1f} | "
        f"GDP={eval_b_v2['mean_output']:,.1f} | Peak|Z|={eval_b_v2['mean_peak_z']:.2f} (max={eval_b_v2['max_peak_z']:.2f}) | "
        f"MaxThr={eval_b_v2['mean_peak_max_threat']:.3f} | r(D,T)={eval_b_v2['r_delay_threat']:+.3f} | "
        f"Margin={eval_b_v2['real_world_sigma_margin']:.2f}σ",
        flush=True,
    )
    print(f"  Mean Z_struct: {[round(x, 4) for x in eval_b_v2['mean_z_struct_by_region']]}", flush=True)
    print(f"  Mean Invest:   {[round(x, 3) for x in eval_b_v2['mean_invest_quotas_by_region']]}", flush=True)
    del eval_env
    gc.collect()
    torch.cuda.empty_cache()

    # Eval C: 500-Seed x 1,000,000-Step Standard Benchmark (CUDA Graph, seed=2026)
    B_1m = 500
    zeros_1m = torch.zeros((B_1m, 1), device=device, dtype=torch.float32)
    st_v2_1m = alloc_batched_state(B_1m, c)
    v2_1m_summary, _ = run_cuda_graph_benchmark(
        policy_name="Learned PPO v2 (Closed-Loop)",
        st=st_v2_1m,
        action_fn=ppo_action_fn(v2_agent, c, zeros_1m),
        c=c,
        sc=sc,
        num_seeds=B_1m,
        max_steps=1_000_000,
        chunk_size=200,
        seed=2026,
    )
    del st_v2_1m
    torch.cuda.empty_cache()

    # Eval D: 200-Seed x 10,000-Step Shocked-Start Recovery (W0=7.5, th0=0.45)
    print("\n=== EVAL D: 200-SEED x 10,000-STEP SHOCKED-START RECOVERY (W0=7.5, th0=0.45) ===", flush=True)
    B_sh = 200
    zeros_sh = torch.zeros((B_sh, 1), device=device, dtype=torch.float32)
    eval_d: List[Dict[str, Any]] = []
    for pname, afn in [
        ("v1 PPO (Open-Loop)", ppo_action_fn(v1_agent, c, zeros_sh)),
        ("Asimov Loophole Policy", asimov_action_fn(c, B_sh)),
        ("v2 PPO (Closed-Loop)", ppo_action_fn(v2_agent, c, zeros_sh)),
    ]:
        dres = run_shocked_start_benchmark(pname, afn, c, sc, w0=7.5, th0=0.45, num_seeds=B_sh, max_steps=10_000)
        eval_d.append(dres)
        print(
            f"  {pname:<24} | Surv {dres['survived']:3d}/200 ({dres['survival_rate']*100:5.1f}%) | "
            f"Coups {dres['coups']:3d} | Alerts {dres['alerts']:3d} | MeanSteps {dres['mean_steps']:7.1f} | "
            f"Max|Z| {dres['max_peak_z']:.2f} | MaxThr {dres['max_peak_max_threat']:.3f}",
            flush=True,
        )

    # Load previous summaries for unified comparison & 6-panel chart
    with open(os.path.join(script_dir, "experiment_1m_6sigma_summary.json")) as f:
        v1_exp_json = json.load(f)
    v1_1k = v1_exp_json["eval_1000steps_10seeds"]["Learned PPO (1.9x-Trained)"]
    asi_1k = v1_exp_json["eval_1000steps_10seeds"]["Asimov Loophole Policy"]

    with open(os.path.join(script_dir, "eval_500seeds_1m_steps_summary.json")) as f:
        prev_500_json = json.load(f)
    v1_1m = next(p for p in prev_500_json["policies"] if "PPO" in p["name"])
    asi_1m = next(p for p in prev_500_json["policies"] if "Asimov" in p["name"])

    zeros_1 = torch.zeros((1, 1), device=device, dtype=torch.float32)
    gdp_v1_1k = _roll_1k_gdp_trajectory(ppo_action_fn(v1_agent, c, zeros_1), c, sc)
    gdp_asi_1k = _roll_1k_gdp_trajectory(asimov_action_fn(c, 1), c, sc)

    out_png = os.path.join(script_dir, "rice_economist_1m_closed_loop_v2_results.png")
    generate_v2_comparison_figure(
        history, eval_a, eval_b_v2, v1_1k, asi_1k, gdp_v1_1k, gdp_asi_1k, v2_1m_summary, v1_1m, asi_1m, eval_d, out_png
    )
    print(f"\nSaved 6-panel comparison plot to: {out_png}", flush=True)

    out_json = os.path.join(script_dir, "experiment_1m_closed_loop_v2_summary.json")
    payload = {
        "train_config": {
            "num_envs": 32,
            "rollout_steps": 256,
            "num_updates": 350,
            "total_steps": 32 * 256 * 350,
            "train_noise_std": 0.00875,
            "noise_multiplier": 1.75,
            "final_lagrange_mult": float(final_lag),
        },
        "eval_a_sensitivity": eval_a,
        "eval_b_1m_1k": {k: v for k, v in eval_b_v2.items() if k != "plot_trajectory"},
        "eval_c_500seeds_1m": {k: v for k, v in v2_1m_summary.items() if k != "raw_death_steps_failures"},
        "eval_d_shocked_200seeds": eval_d,
        "baselines_500seeds_1m": {"v1_ppo": v1_1m, "asimov": asi_1m},
        "training_history": history,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved JSON summary to: {out_json}", flush=True)

    if ARTIFACT_DIR:
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        shutil.copy2(out_json, os.path.join(ARTIFACT_DIR, "experiment_1m_closed_loop_v2_summary.json"))
        shutil.copy2(out_png, os.path.join(ARTIFACT_DIR, "rice_economist_1m_closed_loop_v2_results.png"))


if __name__ == "__main__":
    main()
