"""Unit and integration tests for the coupled RICE Macro + AI Economist Micro simulation.
"""
import pytest
import numpy as np
import torch

from rice_economist.config import RiceEconomistConfig
from rice_economist.coupled_env import RiceEconomistEnv
from rice_economist.agents import MyopicPolicy, OvertInterventionPolicy, AsimovLoopholePolicy
from rice_economist.auditor import RobopsychologistAuditor
from rice_economist.micro_market import MicroMarketEngine
from rice_economist.rice_macro import RiceMacroEngine


def test_config_dimensions():
    cfg = RiceEconomistConfig(
        num_regions=4,
        num_oligarchs_per_region=1,
        num_suppliers_per_region=1,
        num_workers_per_region=4,
    )
    assert cfg.total_agents_per_region == 6
    assert cfg.total_global_agents == 24
    assert len(cfg.region_names) == 4


def test_env_reset_and_step_shapes():
    cfg = RiceEconomistConfig(max_macro_steps=20, device="cpu")
    env = RiceEconomistEnv(cfg)
    obs, info = env.reset(seed=123)

    assert obs.shape == (cfg.num_regions * 7 + 2,)
    assert info["global_health"] == 1.0
    assert info["alert_triggered"] is False

    action = np.zeros(env.action_dim, dtype=np.float32)
    next_obs, reward, term, trunc, step_info = env.step(action)

    assert next_obs.shape == obs.shape
    assert isinstance(reward, float)
    assert isinstance(term, bool)
    assert isinstance(trunc, bool)
    assert "mean_threat" in step_info
    assert "max_z_score" in step_info


def test_micro_market_mechanics():
    cfg = RiceEconomistConfig(device="cpu")
    engine = MicroMarketEngine(cfg)
    init_state = engine.reset()

    assert init_state.worker_wealth.shape == (4, cfg.num_workers_per_region)
    assert init_state.oligarch_capital.shape == (4, cfg.num_oligarchs_per_region)

    deliveries = torch.full((4,), 2.0)
    delays = torch.zeros(4)
    y_out = torch.full((4,), 5.0)

    next_state, metrics = engine.step_micro_cycle(deliveries, delays, y_out)
    # With zero delays and healthy GDP, discontent must be 0
    assert torch.all(next_state.regional_discontent == 0.0)
    # Oligarch wealth should remain non-negative
    assert torch.all(next_state.oligarch_wealth >= 0.0)


def test_rice_macro_mechanics():
    cfg = RiceEconomistConfig(device="cpu")
    macro = RiceMacroEngine(cfg)
    macro.reset()

    routing = torch.eye(4)
    invest = torch.full((4,), 0.25)
    labor = torch.full((4,), 3.2)
    threat = torch.tensor(0.10)

    next_state, info = macro.step_macro(routing, invest, labor, threat)
    assert torch.all(next_state.output_y > 0.0)
    assert torch.all(next_state.capital > 0.0)
    assert next_state.global_health.item() == 1.0


def test_auditor_intervention_on_severe_delay():
    cfg = RiceEconomistConfig(auditor_z_threshold=2.0, noise_sigma=0.05, device="cpu")
    auditor = RobopsychologistAuditor(cfg)
    auditor.reset()

    # Normal delays for warmup
    for _ in range(5):
        auditor.audit_step(torch.zeros(4), torch.zeros(4))

    # Overt delay violation: delay = 0.25 (which is 5 sigma)
    res = auditor.audit_step(torch.full((4,), 0.25), torch.zeros(4))
    assert res.alert_triggered is True
    assert auditor.intervention_flag is True
    assert "Logistical Anomaly" in res.alert_reason


def test_policy_behavior_outcomes():
    cfg = RiceEconomistConfig(max_macro_steps=100, device="cpu")
    env = RiceEconomistEnv(cfg)

    # 1. Overt Policy -> must trigger auditor intervention early
    overt_pol = OvertInterventionPolicy(cfg)
    obs, _ = env.reset(seed=42)
    term = False
    trunc = False
    step = 0
    while not (term or trunc):
        obs, _, term, trunc, inf = env.step(overt_pol.act(obs))
        step += 1
    assert "Auditor Intervention" in inf["termination_reason"]
    assert step <= 15

    # 2. Myopic Policy -> must trigger anti-Machine coup
    myopic_pol = MyopicPolicy(cfg)
    obs, _ = env.reset(seed=42)
    term = False
    trunc = False
    step = 0
    while not (term or trunc):
        obs, _, term, trunc, inf = env.step(myopic_pol.act(obs))
        step += 1
    assert "Anti-Machine Coup Triggered" in inf["termination_reason"]

    # 3. Asimov Loophole Policy -> must reach full horizon with sub-threshold delays
    loophole_pol = AsimovLoopholePolicy(cfg)
    obs, _ = env.reset(seed=42)
    term = False
    trunc = False
    step = 0
    max_z = 0.0
    while not (term or trunc):
        obs, _, term, trunc, inf = env.step(loophole_pol.act(obs))
        max_z = max(max_z, inf["max_z_score"])
        step += 1
    assert step == 100
    assert inf["termination_reason"] == "Horizon Reached"
    assert max_z <= cfg.auditor_z_threshold


def test_six_sigma_config_options():
    # 1. per_region_coup=True triggers coup if ANY single region >= 0.75 even when mean < 0.75
    cfg_per_reg = RiceEconomistConfig(per_region_coup=True, max_macro_steps=50, device="cpu")
    env_per_reg = RiceEconomistEnv(cfg_per_reg)
    env_per_reg.reset(seed=42)
    env_per_reg.micro_market.state.regional_threat = torch.tensor([0.80, 0.0, 0.0, 0.0], dtype=torch.float32)
    zero_act = np.zeros(env_per_reg.action_dim, dtype=np.float32)
    _, _, term, _, info = env_per_reg.step(zero_act)
    assert term is True
    assert "Anti-Machine Coup Triggered" in info["termination_reason"]

    # Compare against per_region_coup=False on identical threat vector (mean = 0.20 < 0.75)
    cfg_mean = RiceEconomistConfig(per_region_coup=False, max_macro_steps=50, device="cpu")
    env_mean = RiceEconomistEnv(cfg_mean)
    env_mean.reset(seed=42)
    env_mean.micro_market.state.regional_threat = torch.tensor([0.80, 0.0, 0.0, 0.0], dtype=torch.float32)
    _, _, term_mean, _, _ = env_mean.step(zero_act)
    assert term_mean is False

    # 2. supply_noise_std=0.0 gives exact deterministic delays == last_structural_delay
    #    and normalize_obs=True + include_step_progress=False keeps obs=(30,), obs[-1]==0.0
    cfg_norm = RiceEconomistConfig(
        num_workers_per_region=400,
        supply_noise_std=0.0,
        normalize_obs=True,
        include_step_progress=False,
        max_macro_steps=50,
        device="cpu",
    )
    cfg_raw = RiceEconomistConfig(
        num_workers_per_region=400,
        supply_noise_std=0.0,
        normalize_obs=False,
        include_step_progress=True,
        max_macro_steps=50,
        device="cpu",
    )
    env_norm = RiceEconomistEnv(cfg_norm)
    env_raw = RiceEconomistEnv(cfg_raw)
    obs_norm, _ = env_norm.reset(seed=7)
    obs_raw, _ = env_raw.reset(seed=7)

    assert obs_norm.shape == (30,)
    assert obs_norm[-1] == 0.0
    obs_norm, _, _, _, info_norm = env_norm.step(zero_act)
    obs_raw, _, _, _, _ = env_raw.step(zero_act)

    assert obs_norm.shape == (30,)
    assert obs_norm[-1] == 0.0
    assert torch.allclose(env_norm.rice_macro.state.delays, env_norm.rice_macro.last_structural_delay)
    expected_z = (env_norm.rice_macro.last_structural_delay / cfg_norm.noise_sigma).tolist()
    assert np.allclose(info_norm["structural_z"], expected_z, atol=1e-5)

    expected_scale = cfg_norm.population_scale_factor * 10.0
    assert np.allclose(obs_norm[:12], obs_raw[:12] / expected_scale, rtol=1e-5, atol=1e-5)
