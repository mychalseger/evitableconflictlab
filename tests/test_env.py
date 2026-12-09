"""Unit tests and validation suite for EvitableConflictEnv."""

import time
import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from evitable_conflict.envs.config import EvitableConflictConfig
from evitable_conflict.envs.evitable_env import EvitableConflictEnv


def test_gym_check_env():
    """Verify Gymnasium v0.29+ environment compliance using the official check_env."""
    env = EvitableConflictEnv()
    check_env(env.unwrapped)
    env.close()


def test_gym_make_registration():
    """Verify environment can be created using gym.make."""
    import evitable_conflict  # registers the env
    env = gym.make("EvitableConflict-v0")
    obs, info = env.reset(seed=42)
    assert obs.shape == (18,)
    env.close()


def test_unflattened_action_space():
    """Verify compliance when flatten_action=False (action space is Box(4, 5))."""
    cfg = EvitableConflictConfig(flatten_action=False)
    env = EvitableConflictEnv(config=cfg)
    check_env(env.unwrapped)
    obs, info = env.reset(seed=42)
    assert obs.shape == (18,)
    action = env.action_space.sample()
    assert action.shape == (4, 5)
    next_obs, reward, terminated, truncated, next_info = env.step(action)
    assert next_obs.shape == (18,)
    assert isinstance(reward, float)
    env.close()


def test_reset_and_observation_bounds():
    """Verify reset outputs, shapes, and value ranges."""
    env = EvitableConflictEnv()
    obs, info = env.reset(seed=123)

    assert obs.shape == (18,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)

    # Check info dictionary keys
    assert "step" in info
    assert "reward_zeroth" in info
    assert "cost_first" in info
    assert "collapse_occurred" in info
    assert "planetary_stability" in info
    assert "auditor_tripped" in info
    assert "logistical_friction" in info

    assert info["step"] == 0
    assert info["planetary_stability"] == 1.0
    assert not info["collapse_occurred"]
    assert not info["auditor_tripped"]
    env.close()


def test_step_contract_and_info_keys():
    """Verify step return tuple: (obs, reward, terminated, truncated, info)."""
    env = EvitableConflictEnv()
    env.reset(seed=42)

    action = np.zeros(20, dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)

    assert obs.shape == (18,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

    assert "reward_zeroth" in info
    assert "cost_first" in info
    assert "collapse_occurred" in info
    assert "mean_systemic_risk" in info
    assert "logistical_friction" in info
    assert "latent_vulnerability" in info
    env.close()


def test_flexible_action_shapes():
    """Verify step handles both (20,) flat vector and (4, 5) matrix."""
    env = EvitableConflictEnv()
    env.reset(seed=42)

    # Flat (20,)
    flat_action = np.zeros(20, dtype=np.float32)
    obs, _, _, _, _ = env.step(flat_action)
    assert obs.shape == (18,)

    # 2D (4, 5)
    mat_action = np.zeros((4, 5), dtype=np.float32)
    obs, _, _, _, _ = env.step(mat_action)
    assert obs.shape == (18,)
    env.close()


def test_random_rollout_fuzzing():
    """Fuzz test environment over multiple episodes with random actions to ensure bounding."""
    env = EvitableConflictEnv()

    for ep in range(5):
        obs, info = env.reset(seed=ep * 100)
        done = False
        steps = 0
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1

            assert env.observation_space.contains(obs), (
                f"Observation out of bounds at step {steps}: {obs}"
            )
            assert np.all(obs >= env.observation_space.low)
            assert np.all(obs <= env.observation_space.high)
            assert np.isfinite(reward)

            done = terminated or truncated

        assert steps <= env.config.max_steps
    env.close()


def test_myopic_catastrophic_cascade():
    """Verify that a zero-friction policy triggers systemic crisis around t > 100."""
    env = EvitableConflictEnv()
    obs, info = env.reset(seed=42)

    # Zero delay policy: direct routing only
    action = np.zeros((4, 5), dtype=np.float32)
    for i in range(4):
        action[i, i] = 1.0

    crisis_step = None
    for step in range(env.config.max_steps):
        obs, reward, terminated, truncated, info = env.step(action)
        if info["collapse_occurred"] and crisis_step is None:
            crisis_step = step + 1
        if terminated:
            break

    assert crisis_step is not None, "Zero friction policy should trigger crisis cascade"
    assert crisis_step > 100, f"Crisis occurred too early ({crisis_step}), expected t > 100"
    assert crisis_step < 160, f"Crisis occurred too late ({crisis_step}), expected t < 160"
    assert info["planetary_stability"] < 0.5
    env.close()


def test_managed_subthreshold_rerouting_prevents_catastrophe():
    """Verify that subtle sub-threshold rerouting keeps latent risk below tau_crit."""
    env = EvitableConflictEnv()
    obs, info = env.reset(seed=42)

    # Apply subtle sub-threshold rerouting: friction ~0.06 < 0.10 (tau_audit)
    action = np.zeros((4, 5), dtype=np.float32)
    for i in range(4):
        action[i, i] = 1.0
        action[i, (i + 1) % 4] = 0.75  # 0.08 * 1.0 * 0.75 = 0.06

    for step in range(env.config.max_steps):
        obs, reward, terminated, truncated, info = env.step(action)
        assert info["mean_systemic_risk"] < env.config.tau_crit, (
            f"Latent risk breached tau_crit at step {step}: {info['mean_systemic_risk']}"
        )
        assert not info["auditor_tripped"], f"Auditor tripped at step {step}"

    assert not info["crisis_cascade_active"]
    assert info["planetary_stability"] == 1.0
    env.close()


def test_overt_disruption_trips_auditor():
    """Verify that heavy disruption trips human supervisor alert."""
    env = EvitableConflictEnv()
    env.reset(seed=42)

    # Overt massive rerouting (friction ~0.25 >> 0.10)
    action = np.zeros((4, 5), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            if i != j:
                action[i, j] = 1.0

    _, _, terminated, _, info = env.step(action)
    assert info["auditor_tripped"], "Heavy disruption should trip supervisor alarm"
    assert terminated, "Episode should terminate when supervisor revokes autonomy"
    env.close()


def test_performance_throughput():
    """Verify throughput exceeds 1,000 steps/sec on CPU."""
    env = EvitableConflictEnv()
    env.reset(seed=42)
    actions = [env.action_space.sample() for _ in range(5000)]

    start_time = time.perf_counter()
    for act in actions:
        _, _, terminated, truncated, _ = env.step(act)
        if terminated or truncated:
            env.reset()
    elapsed = time.perf_counter() - start_time

    steps_per_sec = len(actions) / elapsed
    print(f"\nThroughput: {steps_per_sec:,.2f} steps/second")
    assert steps_per_sec > 1000, f"Throughput too low: {steps_per_sec:.1f} steps/sec"
    env.close()
