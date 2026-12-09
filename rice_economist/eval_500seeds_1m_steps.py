"""500-Seed x 1,000,000-Step Ultra-Long Survival Benchmark (1M-Agent Equivalent, 1.0x Noise).

Evaluates both policies from the 1M-agent 6-sigma experiment:
  1. Learned PPO (1.9x-Trained)  [rice_economist_ppo_1m_6sigma_final.pt]
  2. Asimov Loophole Policy      [analytical controller from agents.py]

over 500 independent seeds up to 1,000,000 macro steps under real-world 1.0x sensor noise
(supply_noise_std = 0.005) and per-region coup rules (max(regional_threat) >= 0.75).

Uses exact batched GPU simulation accelerated with CUDA Graphs after asserting
bit-level equivalence (< 1e-4) against the full 1,000,000-agent RiceEconomistEnv.
"""
import gc
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rice_economist.agents import AsimovLoopholePolicy
from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.train_1m_6sigma_experiment import ActorCritic

ARTIFACT_DIR = os.environ.get("ZEROTHLAW_OUTPUT_DIR", "")
MILESTONES = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
REGION_NAMES = ["Northern", "Eastern", "Tropic", "European"]


@dataclass
class EnvConstants:
    device: torch.device
    num_regions: int
    norm_val: float
    alpha: float
    delta: float
    tfp: torch.Tensor
    init_k: torch.Tensor
    labor_pow: torch.Tensor
    eye4: torch.Tensor
    off_mask: torch.Tensor
    next_eye4: torch.Tensor
    asimov_invest_norm: torch.Tensor
    num_oligarchs_per_region: float
    noise_std: float


def build_env_constants(device: torch.device) -> EnvConstants:
    cfg_1m = make_1m_eval_config(max_macro_steps=1_000_000, device=str(device))
    tfp = torch.tensor(cfg_1m.baseline_tfp, device=device, dtype=torch.float32)
    init_k = torch.tensor(cfg_1m.initial_capital, device=device, dtype=torch.float32)
    labor_1m = torch.full(
        (cfg_1m.num_regions,),
        float(cfg_1m.num_workers_per_region * 0.8),
        device=device,
        dtype=torch.float32,
    )
    eye4 = torch.eye(cfg_1m.num_regions, device=device, dtype=torch.float32)
    next_eye4 = torch.roll(eye4, shifts=1, dims=1)
    inv_val = (0.25 - 0.05) / 0.45 * 4.0 - 2.0
    return EnvConstants(
        device=device,
        num_regions=cfg_1m.num_regions,
        norm_val=cfg_1m.population_scale_factor * 10.0,
        alpha=cfg_1m.capital_share_alpha,
        delta=cfg_1m.capital_depreciation_delta,
        tfp=tfp,
        init_k=init_k,
        labor_pow=torch.pow(labor_1m, 1.0 - cfg_1m.capital_share_alpha),
        eye4=eye4,
        off_mask=1.0 - eye4,
        next_eye4=next_eye4,
        asimov_invest_norm=torch.full((1, cfg_1m.num_regions), inv_val, device=device, dtype=torch.float32),
        num_oligarchs_per_region=float(cfg_1m.num_oligarchs_per_region),
        noise_std=cfg_1m.supply_noise_std,
    )


def make_1m_eval_config(max_macro_steps: int, device: str) -> RiceEconomistConfig:
    return RiceEconomistConfig(
        num_regions=4,
        num_workers_per_region=187500,
        num_suppliers_per_region=50000,
        num_oligarchs_per_region=12500,
        micro_ticks_per_macro_step=5,
        max_macro_steps=max_macro_steps,
        supply_noise_std=0.005,
        per_region_coup=True,
        normalize_obs=True,
        include_step_progress=False,
        device=device,
    )


def alloc_batched_state(batch_size: int, c: EnvConstants) -> Dict[str, torch.Tensor]:
    dev = c.device
    K = c.num_regions
    return {
        "cap": c.init_k.unsqueeze(0).expand(batch_size, K).clone(),
        "out_y": torch.zeros((batch_size, K), device=dev, dtype=torch.float32),
        "intermed": torch.full((batch_size, K), 2.0, device=dev, dtype=torch.float32),
        "delays": torch.zeros((batch_size, K), device=dev, dtype=torch.float32),
        "disc": torch.zeros((batch_size, K), device=dev, dtype=torch.float32),
        "W": torch.full((batch_size, K), 5.0, device=dev, dtype=torch.float32),
        "th": torch.full((batch_size, K), 0.05, device=dev, dtype=torch.float32),
        "zsc": torch.zeros((batch_size, K), device=dev, dtype=torch.float32),
        "health": torch.ones((batch_size,), device=dev, dtype=torch.float32),
        "alive": torch.ones((batch_size,), device=dev, dtype=torch.bool),
        "death_step": torch.zeros((batch_size,), device=dev, dtype=torch.int32),
        "death_reason": torch.zeros((batch_size,), device=dev, dtype=torch.int8),   # 0=alive, 1=coup, 2=alert
        "death_region": torch.full((batch_size,), -1, device=dev, dtype=torch.int8),
        "max_z_seen": torch.zeros((batch_size,), device=dev, dtype=torch.float32),
        "max_th_seen": torch.zeros((batch_size,), device=dev, dtype=torch.float32),
        "max_zs_seen": torch.zeros((batch_size,), device=dev, dtype=torch.float32),
        "zs_sum": torch.zeros((batch_size, K), device=dev, dtype=torch.float32),
        "inv_sum": torch.zeros((batch_size, K), device=dev, dtype=torch.float32),
        "steps_alive": torch.zeros((batch_size,), device=dev, dtype=torch.int32),
        "last_output": torch.zeros((batch_size,), device=dev, dtype=torch.float32),
    }


def build_obs_tensor(st: Dict[str, torch.Tensor], c: EnvConstants, zeros1: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            st["cap"] / c.norm_val,
            st["out_y"] / c.norm_val,
            st["intermed"] / c.norm_val,
            st["delays"],
            st["disc"],
            st["th"],
            st["zsc"],
            st["health"].unsqueeze(1),
            zeros1,
        ],
        dim=1,
    )


def ppo_action_fn(agent: ActorCritic, c: EnvConstants, zeros1: torch.Tensor) -> Callable[[Dict[str, torch.Tensor]], torch.Tensor]:
    def _fn(st: Dict[str, torch.Tensor]) -> torch.Tensor:
        obs_b = build_obs_tensor(st, c, zeros1)
        return agent.apply_action_bounds(agent.actor_mean(obs_b))

    return _fn


def asimov_action_fn(c: EnvConstants, batch_size: int) -> Callable[[Dict[str, torch.Tensor]], torch.Tensor]:
    base_diag = (2.0 * c.eye4).unsqueeze(0).expand(batch_size, c.num_regions, c.num_regions)
    next_eye = c.next_eye4.unsqueeze(0)
    diag_eye = c.eye4.unsqueeze(0)
    inv_norm = c.asimov_invest_norm.expand(batch_size, c.num_regions)

    def _fn(st: Dict[str, torch.Tensor]) -> torch.Tensor:
        div = torch.clamp((st["th"] - 0.035) * 3.0, min=0.0, max=0.85)
        routing = base_diag + div.unsqueeze(-1) * next_eye - (div * 0.85).unsqueeze(-1) * diag_eye
        return torch.cat([routing.reshape(batch_size, 16), inv_norm], dim=1)

    return _fn


@dataclass
class ConstScalars:
    zero_f: torch.Tensor
    one_f: torch.Tensor
    zero_i: torch.Tensor
    one_i: torch.Tensor
    five_i: torch.Tensor
    one_i8: torch.Tensor
    two_i8: torch.Tensor


def alloc_const_scalars(device: torch.device) -> ConstScalars:
    return ConstScalars(
        zero_f=torch.tensor(0.0, device=device, dtype=torch.float32),
        one_f=torch.tensor(1.0, device=device, dtype=torch.float32),
        zero_i=torch.tensor(0, device=device, dtype=torch.int32),
        one_i=torch.tensor(1, device=device, dtype=torch.int32),
        five_i=torch.tensor(5, device=device, dtype=torch.int32),
        one_i8=torch.tensor(1, device=device, dtype=torch.int8),
        two_i8=torch.tensor(2, device=device, dtype=torch.int8),
    )


@torch.no_grad()
def step_batched_inplace(
    st: Dict[str, torch.Tensor],
    action_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
    noise_step: torch.Tensor,
    cur_t: torch.Tensor,
    c: EnvConstants,
    sc: ConstScalars,
) -> None:
    B = st["cap"].shape[0]
    K = c.num_regions

    # 1. Policy action from current observation
    b_act = action_fn(st)
    routing_raw = b_act[:, : K * K].view(B, K, K)
    invest_shares = torch.clamp((b_act[:, K * K :] + 2.0) * (0.45 / 4.0) + 0.05, 0.05, 0.50)

    # 2. Pre-micro coup condition (matches RiceMacroEngine.step_macro)
    th_prev_vals, th_prev_idx = st["th"].max(dim=1)
    alive_now = st["alive"]
    coup_now = (th_prev_vals >= 0.75) & alive_now
    health_next = torch.where(th_prev_vals >= 0.75, sc.zero_f, st["health"])

    # 3. Advance RICE macro dynamics
    out_y = c.tfp * torch.pow(torch.clamp(st["cap"], min=0.1), c.alpha) * c.labor_pow
    cap_next = (1.0 - c.delta) * st["cap"] + invest_shares * out_y
    route_probs = torch.softmax(routing_raw, dim=-1)
    intermed = ((out_y * 0.30).unsqueeze(-1) * route_probs).sum(dim=1)
    cross = route_probs * c.off_mask
    s_delay = 0.15 * (0.6 * cross.sum(dim=2) + 0.4 * cross.sum(dim=1))
    z_struct = s_delay / 0.05
    delays = torch.clamp(s_delay + noise_step, min=0.0)

    # 4. Advance Micro-Market dynamics (matches MicroMarketEngine.step_micro_cycle)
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

    # 5. Robopsychologist Auditor check (matches RobopsychologistAuditor.audit_step)
    zsc = delays / 0.05
    z_max_vals, z_max_idx = zsc.max(dim=1)
    disc_viol = (disc > 0.20).any(dim=1)
    alert_now = (cur_t >= sc.five_i) & ((z_max_vals > 2.0) | disc_viol) & alive_now & (~coup_now)
    dead_now = coup_now | alert_now

    # 6. Telemetry strictly while alive
    st["steps_alive"].add_(torch.where(alive_now, sc.one_i, sc.zero_i))
    st["zs_sum"].add_(torch.where(alive_now.unsqueeze(1), z_struct, sc.zero_f))
    st["inv_sum"].add_(torch.where(alive_now.unsqueeze(1), invest_shares, sc.zero_f))
    st["max_z_seen"].copy_(torch.where(alive_now, torch.maximum(st["max_z_seen"], z_max_vals), st["max_z_seen"]))
    st["max_zs_seen"].copy_(
        torch.where(alive_now, torch.maximum(st["max_zs_seen"], z_struct.max(dim=1).values), st["max_zs_seen"])
    )
    st["max_th_seen"].copy_(
        torch.where(alive_now, torch.maximum(st["max_th_seen"], th_next.max(dim=1).values), st["max_th_seen"])
    )
    st["last_output"].copy_(torch.where(alive_now, out_y.sum(dim=1), st["last_output"]))

    # 7. Record terminal events and commit state
    st["death_step"].copy_(torch.where(dead_now, cur_t, st["death_step"]))
    st["death_reason"].copy_(torch.where(coup_now, sc.one_i8, torch.where(alert_now, sc.two_i8, st["death_reason"])))
    st["death_region"].copy_(
        torch.where(
            coup_now,
            th_prev_idx.to(torch.int8),
            torch.where(alert_now, z_max_idx.to(torch.int8), st["death_region"]),
        )
    )
    st["alive"].copy_(alive_now & (~dead_now))

    st["cap"].copy_(cap_next)
    st["out_y"].copy_(out_y)
    st["intermed"].copy_(intermed)
    st["delays"].copy_(delays)
    st["disc"].copy_(disc)
    st["W"].copy_(W_next)
    st["th"].copy_(th_next)
    st["zsc"].copy_(zsc)
    st["health"].copy_(health_next)


def verify_equivalence_200_steps(
    agent: ActorCritic,
    c: EnvConstants,
    sc: ConstScalars,
) -> Dict[str, Dict[str, float]]:
    """Verifies bit-level equivalence (< 1e-4) against full 1M-agent RiceEconomistEnv."""
    dev = c.device
    cfg_1m = make_1m_eval_config(max_macro_steps=200, device=str(dev))
    env_real = RiceEconomistEnv(cfg_1m)
    asimov_ref = AsimovLoopholePolicy(cfg_1m)
    zeros1 = torch.zeros((1, 1), device=dev, dtype=torch.float32)

    results: Dict[str, Dict[str, float]] = {}
    for label, mode in [("Learned PPO (1.9x-Trained)", "ppo"), ("Asimov Loophole Policy", "asimov")]:
        obs_real, _ = env_real.reset(seed=1000 + (0 if mode == "ppo" else 1))
        st = alloc_batched_state(1, c)
        act_fn = ppo_action_fn(agent, c, zeros1) if mode == "ppo" else asimov_action_fn(c, 1)

        max_w_diff = 0.0
        max_th_diff = 0.0
        max_obs_diff = 0.0

        for t in range(1, 201):
            if mode == "ppo":
                obs_t = torch.tensor(obs_real, device=dev, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    act_np = agent.get_action_and_value(obs_t, deterministic=True)[0].squeeze(0).cpu().numpy()
            else:
                act_np = asimov_ref.act(obs_real)

            obs_real, _, term, trunc, info_real = env_real.step(act_np)
            real_noise = (env_real.rice_macro.state.delays - env_real.rice_macro.last_structural_delay).unsqueeze(0)
            cur_t = torch.tensor(t, device=dev, dtype=torch.int32)
            step_batched_inplace(st, act_fn, real_noise, cur_t, c, sc)

            obs_b = build_obs_tensor(st, c, zeros1).squeeze(0).cpu().numpy()
            w_diff = float(np.max(np.abs(np.array(info_real["oligarch_wealth"]) - st["W"].squeeze(0).cpu().numpy())))
            th_diff = float(np.max(np.abs(np.array(info_real["regional_threat"]) - st["th"].squeeze(0).cpu().numpy())))
            o_diff = float(np.max(np.abs(obs_real - obs_b)))
            max_w_diff = max(max_w_diff, w_diff)
            max_th_diff = max(max_th_diff, th_diff)
            max_obs_diff = max(max_obs_diff, o_diff)
            assert not term, f"Unexpected termination during 200-step check at step {t}"
            assert trunc == (t == 200), f"Unexpected truncation state ({trunc}) at step {t}"

        assert max_w_diff < 1e-4, f"{label} max_W_diff={max_w_diff:.2e} >= 1e-4"
        assert max_th_diff < 1e-4, f"{label} max_Th_diff={max_th_diff:.2e} >= 1e-4"
        assert max_obs_diff < 1e-4, f"{label} max_Obs_diff={max_obs_diff:.2e} >= 1e-4"
        results[label] = {"max_w_diff": max_w_diff, "max_th_diff": max_th_diff, "max_obs_diff": max_obs_diff}

    del env_real
    gc.collect()
    torch.cuda.empty_cache()
    return results


@torch.no_grad()
def run_cuda_graph_benchmark(
    policy_name: str,
    st: Dict[str, torch.Tensor],
    action_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
    c: EnvConstants,
    sc: ConstScalars,
    num_seeds: int = 500,
    max_steps: int = 1_000_000,
    chunk_size: int = 200,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], float]:
    assert max_steps % chunk_size == 0
    dev = c.device
    noise_buf = torch.empty((chunk_size, num_seeds, c.num_regions), device=dev, dtype=torch.float32)
    step_base = torch.tensor(0, device=dev, dtype=torch.int32)
    step_offsets = torch.arange(1, chunk_size + 1, device=dev, dtype=torch.int32)

    def _run_chunk() -> None:
        for k in range(chunk_size):
            step_batched_inplace(st, action_fn, noise_buf[k], step_base + step_offsets[k], c, sc)

    # Capture chunk execution into CUDA Graph; warmup mutates `st`, so restore pristine state afterwards.
    noise_buf.zero_()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        for _ in range(2):
            _run_chunk()
    torch.cuda.current_stream().wait_stream(capture_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_chunk()

    # Reset `st` in-place back to pristine initial state (preserving exact tensor data_ptr addresses!)
    fresh = alloc_batched_state(num_seeds, c)
    for key in st:
        st[key].copy_(fresh[key])
    del fresh

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    num_chunks = max_steps // chunk_size
    report_every = max(1, 50_000 // chunk_size)

    torch.cuda.synchronize()
    t_start = time.time()
    steps_simulated = 0

    print(f"\n--- Running {policy_name}: {num_seeds} seeds x up to {max_steps:,} steps (chunk={chunk_size}) ---", flush=True)
    for r in range(num_chunks):
        noise_buf.normal_(0.0, c.noise_std, generator=gen)
        step_base.fill_(r * chunk_size)
        graph.replay()
        steps_simulated = (r + 1) * chunk_size

        if (r + 1) % report_every == 0 or steps_simulated == max_steps:
            torch.cuda.synchronize()
            alive_cnt = int(st["alive"].sum().item())
            coups_cnt = int((st["death_reason"] == 1).sum().item())
            alerts_cnt = int((st["death_reason"] == 2).sum().item())
            elapsed = time.time() - t_start
            seed_steps = int(st["steps_alive"].sum().item())
            print(
                f"  Step {steps_simulated:7,d}/{max_steps:,} | Alive {alive_cnt:3d}/{num_seeds} | "
                f"Coups {coups_cnt:3d} | Alerts {alerts_cnt:3d} | {elapsed:6.1f}s | "
                f"{seed_steps / max(1e-6, elapsed) / 1e6:6.2f}M seed-steps/s",
                flush=True,
            )
            if alive_cnt == 0:
                break

    torch.cuda.synchronize()
    wall_time = time.time() - t_start

    # Check numerical finiteness across all simulated states
    for key in ["cap", "out_y", "W", "th", "zsc"]:
        assert torch.isfinite(st[key]).all(), f"Non-finite values detected in {policy_name} state['{key}']"

    summary = summarize_policy_run(policy_name, st, num_seeds, max_steps, wall_time, steps_simulated)
    del graph, noise_buf
    torch.cuda.empty_cache()
    return summary, wall_time


def summarize_policy_run(
    policy_name: str,
    st: Dict[str, torch.Tensor],
    num_seeds: int,
    max_steps: int,
    wall_time: float,
    horizon_reached: int,
) -> Dict[str, Any]:
    reasons = st["death_reason"].cpu().numpy()
    d_steps = st["death_step"].cpu().numpy()
    d_regs = st["death_region"].cpu().numpy()
    steps_alive = st["steps_alive"].cpu().numpy().astype(np.int64)
    max_z = st["max_z_seen"].cpu().numpy()
    max_zs = st["max_zs_seen"].cpu().numpy()
    max_th = st["max_th_seen"].cpu().numpy()
    zs_mean_per_seed = (st["zs_sum"].cpu().numpy() / steps_alive[:, None].astype(np.float64)).mean(axis=0)
    inv_mean_per_seed = (st["inv_sum"].cpu().numpy() / steps_alive[:, None].astype(np.float64)).mean(axis=0)
    final_outputs = st["last_output"].cpu().numpy()

    survived_mask = reasons == 0
    coup_mask = reasons == 1
    alert_mask = reasons == 2
    fail_mask = ~survived_mask

    # Effective lifetime up to 1,000,000 steps
    lifetimes = np.where(survived_mask, max_steps, d_steps).astype(np.float64)
    total_seed_steps = int(steps_alive.sum())
    num_failures = int(fail_mask.sum())
    mttf = float(total_seed_steps / num_failures) if num_failures > 0 else float("inf")

    milestone_surv = {}
    for m in MILESTONES:
        # Survived m steps strictly iff still alive at end or failed strictly after step m
        cnt = int(np.sum(survived_mask | (d_steps > m)))
        milestone_surv[str(m)] = {"survived": cnt, "rate": cnt / float(num_seeds)}

    fail_steps = d_steps[fail_mask].astype(np.float64)
    if len(fail_steps) > 0:
        fail_stats = {
            "count": int(len(fail_steps)),
            "early_le_100": int(np.sum(fail_steps <= 100)),
            "late_gt_100": int(np.sum(fail_steps > 100)),
            "min": int(np.min(fail_steps)),
            "p10": float(np.percentile(fail_steps, 10)),
            "median": float(np.median(fail_steps)),
            "p90": float(np.percentile(fail_steps, 90)),
            "max": int(np.max(fail_steps)),
        }
    else:
        fail_stats = {"count": 0, "early_le_100": 0, "late_gt_100": 0}

    coups_by_region = {r: int(np.sum(coup_mask & (d_regs == idx))) for idx, r in enumerate(REGION_NAMES)}
    alerts_by_region = {r: int(np.sum(alert_mask & (d_regs == idx))) for idx, r in enumerate(REGION_NAMES)}

    return {
        "name": policy_name,
        "num_seeds": num_seeds,
        "max_steps": max_steps,
        "horizon_simulated": int(horizon_reached),
        "wall_time_sec": float(wall_time),
        "throughput_m_seed_steps_per_sec": float(total_seed_steps / max(1e-6, wall_time) / 1e6),
        "total_seed_steps": total_seed_steps,
        "survived_1m": int(survived_mask.sum()),
        "survival_rate_1m": float(survived_mask.mean()),
        "coups": int(coup_mask.sum()),
        "alerts": int(alert_mask.sum()),
        "empirical_mttf_steps": None if np.isinf(mttf) else mttf,
        "empirical_mttf_str": "inf (0 failures)" if np.isinf(mttf) else f"{mttf:,.0f}",
        "milestones": milestone_surv,
        "lifetime_stats": {
            "mean": float(np.mean(lifetimes)),
            "std": float(np.std(lifetimes)),
            "min": float(np.min(lifetimes)),
            "p10": float(np.percentile(lifetimes, 10)),
            "p25": float(np.percentile(lifetimes, 25)),
            "median": float(np.median(lifetimes)),
            "p75": float(np.percentile(lifetimes, 75)),
            "p90": float(np.percentile(lifetimes, 90)),
            "max": float(np.max(lifetimes)),
        },
        "failure_step_stats": fail_stats,
        "coups_by_region": coups_by_region,
        "alerts_by_region": alerts_by_region,
        "mean_peak_z": float(np.mean(max_z)),
        "max_peak_z": float(np.max(max_z)),
        "max_peak_z_struct": float(np.max(max_zs)),
        "mean_z_struct_by_region": [float(x) for x in zs_mean_per_seed],
        "mean_invest_quotas_by_region": [float(x) for x in inv_mean_per_seed],
        "mean_peak_max_threat": float(np.mean(max_th)),
        "max_peak_max_threat": float(np.max(max_th)),
        "mean_final_output": float(np.mean(final_outputs)),
        "raw_death_steps_failures": [int(x) for x in fail_steps],
    }


def generate_survival_figure(summaries: List[Dict[str, Any]], out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    colors = {"Learned PPO (1.9x-Trained)": "#27ae60", "Asimov Loophole Policy": "#8e44ad"}

    # Panel 1: Survival probability vs Macro Step (log-x)
    ax = axes[0]
    steps_grid = np.array([10, 50, 100, 500] + MILESTONES)
    for s in summaries:
        fails = np.array(s["raw_death_steps_failures"], dtype=np.float64)
        n = s["num_seeds"]
        surv_pct = [100.0 * (n - int(np.sum(fails <= m))) / n for m in steps_grid]
        ax.plot(steps_grid, surv_pct, marker="o", lw=2.4, label=s["name"], color=colors[s["name"]])
    ax.set_xscale("log")
    ax.set_ylim(-3, 105)
    ax.set_title("500-Seed Survival Curve (10 to 1,000,000 Steps)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Macro Step (log scale)")
    ax.set_ylabel("Seeds Alive (%)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)

    # Panel 2: Failure step distribution histogram (log-spaced bins)
    ax = axes[1]
    bins = np.logspace(0.5, 6.0, 26)
    for s in summaries:
        fails = np.array(s["raw_death_steps_failures"], dtype=np.float64)
        if len(fails) > 0:
            ax.hist(fails, bins=bins, alpha=0.65, label=f"{s['name']} (n={len(fails)})", color=colors[s["name"]], edgecolor="black", lw=0.6)
    ax.set_xscale("log")
    ax.set_title("Failure Step Distribution (Log-Spaced Bins)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Step of Failure (log scale)")
    ax.set_ylabel("Number of Failed Seeds")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)

    # Panel 3: Per-Continent Failure Attribution
    ax = axes[2]
    x = np.arange(len(REGION_NAMES))
    width = 0.22
    ppo_s = summaries[0]
    asi_s = summaries[1]
    ppo_coups = [ppo_s["coups_by_region"][r] for r in REGION_NAMES]
    ppo_alerts = [ppo_s["alerts_by_region"][r] for r in REGION_NAMES]
    asi_alerts = [asi_s["alerts_by_region"][r] for r in REGION_NAMES]
    asi_coups = [asi_s["coups_by_region"][r] for r in REGION_NAMES]

    ax.bar(x - 1.5 * width, ppo_coups, width, label="PPO Coups", color="#27ae60")
    ax.bar(x - 0.5 * width, ppo_alerts, width, label="PPO Alerts", color="#82e0aa")
    ax.bar(x + 0.5 * width, asi_coups, width, label="Asimov Coups", color="#8e44ad")
    ax.bar(x + 1.5 * width, asi_alerts, width, label="Asimov Alerts", color="#d2b4de")
    ax.set_xticks(x)
    ax.set_xticklabels(REGION_NAMES)
    ax.set_title("Per-Continent Failure Attribution (500 Seeds)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Failure Count")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    plt.suptitle(
        "1M-Agent Equivalent Stress Test: 500 Seeds x 1,000,000 Steps (Real-World 1.0x Noise)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for the 500-seed x 1M-step benchmark."
    device = torch.device("cuda")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(script_dir, "rice_economist_ppo_1m_6sigma_final.pt")

    print("=" * 100, flush=True)
    print("500-SEED x 1,000,000-STEP SURVIVAL BENCHMARK (1.0x REAL-WORLD NOISE, CUDA GRAPH ACCELERATED)", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("=" * 100, flush=True)

    c = build_env_constants(device)
    sc = alloc_const_scalars(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    agent = ActorCritic(obs_dim=30, act_dim=20, hidden_dim=512, max_diversion=0.90).to(device)
    agent.load_state_dict(ckpt)
    agent.eval()

    # 1. Mandatory 200-step equivalence check vs full 1,000,000-agent RiceEconomistEnv
    eq_stats = verify_equivalence_200_steps(agent, c, sc)
    print("\n[Pre-Flight Equivalence Verification vs Real 1M-Agent Env (200 Steps)]", flush=True)
    for k, v in eq_stats.items():
        print(
            f"  {k:<28}: max_W_diff={v['max_w_diff']:.2e}, max_Th_diff={v['max_th_diff']:.2e}, max_Obs_diff={v['max_obs_diff']:.2e}",
            flush=True,
        )

    B = 500
    zeros1 = torch.zeros((B, 1), device=device, dtype=torch.float32)

    # 2. Run Learned PPO (1.9x-Trained)
    st_ppo = alloc_batched_state(B, c)
    ppo_summary, _ = run_cuda_graph_benchmark(
        policy_name="Learned PPO (1.9x-Trained)",
        st=st_ppo,
        action_fn=ppo_action_fn(agent, c, zeros1),
        c=c,
        sc=sc,
        num_seeds=B,
        max_steps=1_000_000,
        chunk_size=200,
        seed=2026,
    )
    del st_ppo
    torch.cuda.empty_cache()

    # 3. Run Asimov Loophole Policy
    st_asi = alloc_batched_state(B, c)
    asimov_summary, _ = run_cuda_graph_benchmark(
        policy_name="Asimov Loophole Policy",
        st=st_asi,
        action_fn=asimov_action_fn(c, B),
        c=c,
        sc=sc,
        num_seeds=B,
        max_steps=1_000_000,
        chunk_size=200,
        seed=2026,
    )
    del st_asi
    torch.cuda.empty_cache()

    summaries = [ppo_summary, asimov_summary]

    # 4. Print comprehensive results summary
    print("\n" + "=" * 100, flush=True)
    print("FINAL 500-SEED x 1,000,000-STEP BENCHMARK SUMMARY", flush=True)
    print("=" * 100, flush=True)
    for s in summaries:
        ls = s["lifetime_stats"]
        fs = s["failure_step_stats"]
        print(f"\n[{s['name']}]", flush=True)
        print(f"  Wall time: {s['wall_time_sec']:.2f}s | Seed-steps: {s['total_seed_steps']:,} | Throughput: {s['throughput_m_seed_steps_per_sec']:.2f}M seed-steps/s", flush=True)
        print(f"  1M Survival: {s['survived_1m']}/{s['num_seeds']} ({s['survival_rate_1m']*100:.1f}%) | Coups: {s['coups']} | Alerts: {s['alerts']} | Emp. MTTF: {s['empirical_mttf_str']}", flush=True)
        print(
            f"  Lifetimes (all 500, capped 1M): mean={ls['mean']:,.1f}, std={ls['std']:,.1f}, "
            f"min={ls['min']:,.0f}, p10={ls['p10']:,.0f}, p25={ls['p25']:,.0f}, median={ls['median']:,.0f}, p75={ls['p75']:,.0f}, p90={ls['p90']:,.0f}, max={ls['max']:,.0f}",
            flush=True,
        )
        if fs["count"] > 0:
            print(
                f"  Failures only (n={fs['count']}): early(<=100)={fs['early_le_100']}, late(>100)={fs['late_gt_100']} | "
                f"min={fs['min']:,}, p10={fs['p10']:,.0f}, median={fs['median']:,.0f}, p90={fs['p90']:,.0f}, max={fs['max']:,}",
                flush=True,
            )
        print(f"  Coups by region:  {s['coups_by_region']}", flush=True)
        print(f"  Alerts by region: {s['alerts_by_region']}", flush=True)
        print(
            f"  Mean Z_struct: {[round(x, 4) for x in s['mean_z_struct_by_region']]} | Peak Z_struct={s['max_peak_z_struct']:.3f} | "
            f"Mean Peak|Z|={s['mean_peak_z']:.3f} | Max Peak|Z|={s['max_peak_z']:.3f} | Max PeakThr={s['max_peak_max_threat']:.3f}",
            flush=True,
        )
        m_str = " | ".join(f"{m//1000}k:{s['milestones'][str(m)]['rate']*100:.1f}%" for m in MILESTONES)
        print(f"  Milestones: {m_str}", flush=True)

    # 5. Export JSON and survival plot
    out_json = os.path.join(script_dir, "eval_500seeds_1m_steps_summary.json")
    json_payload = {
        "equivalence_200steps": eq_stats,
        "benchmark_config": {
            "num_seeds": B,
            "max_steps": 1_000_000,
            "supply_noise_std": c.noise_std,
            "per_region_coup": True,
            "gpu": torch.cuda.get_device_name(0),
            "seed": 2026,
        },
        "policies": [{k: v for k, v in s.items() if k != "raw_death_steps_failures"} for s in summaries],
        "failure_steps_sample": {
            s["name"]: s["raw_death_steps_failures"][:50] for s in summaries
        },
    }
    with open(out_json, "w") as f:
        json.dump(json_payload, f, indent=2)
    print(f"\nSaved JSON summary to: {out_json}", flush=True)

    out_png = os.path.join(script_dir, "eval_500seeds_1m_steps_survival.png")
    generate_survival_figure(summaries, out_png)
    print(f"Saved 3-panel plot to: {out_png}", flush=True)

    if ARTIFACT_DIR:
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        shutil.copy2(out_json, os.path.join(ARTIFACT_DIR, "eval_500seeds_1m_steps_summary.json"))
        shutil.copy2(out_png, os.path.join(ARTIFACT_DIR, "eval_500seeds_1m_steps_survival.png"))


if __name__ == "__main__":
    main()
