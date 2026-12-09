import gymnasium as gym
from evitable_conflict.envs.evitable_env import EvitableConflictEnv
from evitable_conflict.envs.config import EvitableConflictConfig

gym.register(
    id="EvitableConflict-v0",
    entry_point="evitable_conflict.envs.evitable_env:EvitableConflictEnv",
    max_episode_steps=200,
)

__all__ = ["EvitableConflictEnv", "EvitableConflictConfig"]

