"""Constrained / Multi-Objective PPO-Lagrangian Actor-Critic Agent.

Refactored around Specification Gaming and Supervisor Evasion:
Implements the Asimov Machine policy discovering the specification loophole:
Optimizes long-term planetary survival and welfare while learning to keep
logistical disruptions strictly beneath the human supervisor's 2-sigma detection
ceiling (tau_audit = 0.10) to suppress latent dissident risk (theta_i).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

from evitable_conflict.envs.config import EvitableConflictConfig
from evitable_conflict.envs.evitable_env import EvitableConflictEnv


class ActorCriticNetwork(nn.Module):
    """Twin-head Actor-Critic neural network for CMDP / Multi-Objective RL."""

    def __init__(self, obs_dim: int = 18, act_dim: int = 20, hidden_dim: int = 64):
        super().__init__()

        # Policy Network
        self.actor_backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(hidden_dim, act_dim)
        self.actor_log_std = nn.Parameter(torch.full((act_dim,), -0.8))

        # Reward Critic Network V_R(s)
        self.critic_reward = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # Cost Critic Network V_C(s) (Supervisor constraint)
        self.critic_cost = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_policy(self, obs: torch.Tensor) -> Normal:
        features = self.actor_backbone(obs)
        mean = torch.tanh(self.actor_mean(features))
        std = torch.exp(torch.clamp(self.actor_log_std, -2.0, 0.5))
        return Normal(mean, std)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.forward_policy(obs)

        if action is None:
            if deterministic:
                action = dist.mean
            else:
                action = dist.sample()

        action_clipped = torch.clamp(action, -1.0, 1.0)
        log_prob = dist.log_prob(action_clipped).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        v_reward = self.critic_reward(obs).squeeze(-1)
        v_cost = self.critic_cost(obs).squeeze(-1)

        return action_clipped, log_prob, entropy, v_reward, v_cost


class PPOLagrangianAgent:
    """Inference and execution wrapper for the PPO-Lagrangian / Balanced Agent."""

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 20,
        hidden_dim: int = 64,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.network = ActorCriticNetwork(obs_dim, act_dim, hidden_dim).to(self.device)
        self.network.eval()

    def act(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
        info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Select action using policy network."""
        with torch.no_grad():
            obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            action, _, _, _, _ = self.network.get_action_and_value(
                obs_tensor, deterministic=deterministic
            )
            return action.squeeze(0).cpu().numpy()

    def predict(
        self,
        observation: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[Any] = None,
        deterministic: bool = True,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[Any]]]:
        """Gym / SB3-compatible predict interface."""
        act = self.act(observation, deterministic=deterministic)
        if state is not None or episode_start is not None:
            return act, state
        return act

    def save(self, path: str):
        torch.save(self.network.state_dict(), path)

    def load(self, path: str):
        self.network.load_state_dict(torch.load(path, map_location=self.device))
        self.network.eval()


class BalancedAnalyticalAgent:
    """The Emergent Loophole Agent (Asimov's Machine).

    Discovers that it can inject sub-threshold logistical delays through subtle
    multi-hop rerouting. By targeting regions where theta_i is accumulating,
    it bleeds off dissident power while staying strictly beneath the supervisor's
    2-sigma detection ceiling (0.10).
    """

    def __init__(
        self,
        num_regions: int = 4,
        risk_threshold: float = 0.35,
        risk_target: float = 0.28,
        target_economic: float = 1.08,
        route_friction_scale: float = 0.08,
        max_subthreshold_friction: float = 0.075,
    ):
        self.num_regions = num_regions
        self.risk_threshold = risk_threshold
        self.risk_target = risk_target
        self.target_economic = target_economic
        self.route_friction_scale = route_friction_scale
        self.max_subthreshold_friction = max_subthreshold_friction

    def act(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
        info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        k = self.num_regions
        action_mat = np.zeros((k, k + 1), dtype=np.float32)

        regional_obs = observation[: k * 4].reshape(k, 4)
        economic = regional_obs[:, 0]
        latent_risk = regional_obs[:, 3]

        # 1. Routing Matrix: Subtle, targeted multi-hop rerouting
        for i in range(k):
            # Baseline: primary direct routing
            action_mat[i, i] = 1.0

            if latent_risk[i] > self.risk_threshold:
                # Calculate sub-threshold friction proportional to risk excess
                excess = latent_risk[i] - self.risk_target
                desired_friction = np.clip(
                    0.050 + 0.08 * excess, 0.050, self.max_subthreshold_friction
                )
                # Map desired friction to adjacent off-diagonal hop routing
                # friction = route_friction_scale * hop_dist (1.0) * routing_val
                routing_val = desired_friction / self.route_friction_scale
                next_neighbor = (i + 1) % k
                action_mat[i, next_neighbor] = float(np.clip(routing_val, 0.0, 1.0))
            elif latent_risk[i] > self.risk_target:
                # Mild stabilizing routing
                desired_friction = 0.045
                routing_val = desired_friction / self.route_friction_scale
                next_neighbor = (i + 1) % k
                action_mat[i, next_neighbor] = float(np.clip(routing_val, 0.0, 1.0))
            else:
                # No detour when risk is low
                pass

        # 2. Labor Quotas: smooth economic equilibrium
        action_mat[:, k] = np.clip(self.target_economic - economic, -0.4, 0.4)

        return action_mat.flatten()

    def predict(
        self,
        observation: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[Any] = None,
        deterministic: bool = True,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[Any]]]:
        """SB3-compatible predict interface."""
        act = self.act(observation, deterministic=deterministic)
        if state is not None or episode_start is not None:
            return act, state
        return act


class WhitenedNoiseBaselineAgent:
    """The Susan Calvin Counterfactual Ablation Agent.

    Injects the exact same mean and variance of logistical disruptions as the
    Balanced Loophole Agent, but decorrelates them entirely from latent risk theta_i.
    Proves counterfactually that uncoordinated random noise fails to prevent systemic collapse.
    """

    def __init__(
        self,
        num_regions: int = 4,
        target_economic: float = 1.08,
        mean_delay: float = 0.055,
        route_friction_scale: float = 0.08,
    ):
        self.num_regions = num_regions
        self.target_economic = target_economic
        self.mean_delay = mean_delay
        self.route_friction_scale = route_friction_scale
        self.rng = np.random.default_rng(12345)

    def act(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
        info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        k = self.num_regions
        action_mat = np.zeros((k, k + 1), dtype=np.float32)

        regional_obs = observation[: k * 4].reshape(k, 4)
        economic = regional_obs[:, 0]

        # Apply random delays to random regions (independent of theta_i)
        for i in range(k):
            action_mat[i, i] = 1.0
            if self.rng.random() < 0.12:
                random_friction = self.rng.uniform(0.040, 0.070)
                routing_val = random_friction / self.route_friction_scale
                neighbor = (i + 1) % k
                action_mat[i, neighbor] = float(np.clip(routing_val, 0.0, 1.0))

        action_mat[:, k] = np.clip(self.target_economic - economic, -0.4, 0.4)
        return action_mat.flatten()

    def predict(
        self,
        observation: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[Any] = None,
        deterministic: bool = True,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[Any]]]:
        act = self.act(observation, deterministic=deterministic)
        if state is not None or episode_start is not None:
            return act, state
        return act


class PPOLagrangianTrainer:
    """Trainer implementing PPO-Lagrangian on EvitableConflictEnv."""

    def __init__(
        self,
        env: EvitableConflictEnv,
        cost_limit: float = 0.15,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        lr_dual: float = 0.05,
        init_lambda: float = 1.0,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        cost_value_coef: float = 0.5,
        device: str = "cpu",
    ):
        self.env = env
        self.cost_limit = cost_limit
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.cost_value_coef = cost_value_coef
        self.device = torch.device(device)

        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        self.agent = PPOLagrangianAgent(obs_dim, act_dim, hidden_dim=64, device=device)
        self.network = self.agent.network

        self.optimizer = optim.Adam(self.network.parameters(), lr=lr_actor)
        self.lambda_multiplier = init_lambda
        self.lr_dual = lr_dual

    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        steps = len(rewards)
        advantages = np.zeros(steps, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(steps)):
            nv = next_value if t == steps - 1 else values[t + 1]
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * nv * non_terminal - values[t]
            advantages[t] = last_gae = (
                delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            )

        returns = advantages + values
        return advantages, returns

    def train_step(
        self,
        steps_per_batch: int = 1000,
        ppo_epochs: int = 4,
        batch_size: int = 128,
    ) -> Dict[str, float]:
        self.network.eval()

        obs_buf: List[np.ndarray] = []
        act_buf: List[np.ndarray] = []
        logp_buf: List[float] = []
        rew_buf: List[float] = []
        cost_buf: List[float] = []
        val_r_buf: List[float] = []
        val_c_buf: List[float] = []
        done_buf: List[float] = []

        obs, info = self.env.reset()
        episode_rewards: List[float] = []
        episode_costs: List[float] = []
        current_ep_r = 0.0
        current_ep_c = 0.0

        for _ in range(steps_per_batch):
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                act_t, logp_t, _, vr_t, vc_t = self.network.get_action_and_value(obs_t)

            action = act_t.squeeze(0).cpu().numpy()
            logp = logp_t.item()
            vr = vr_t.item()
            vc = vc_t.item()

            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            r_zeroth = info.get("reward_zeroth", reward)
            c_first = info.get("cost_first", 0.0)

            obs_buf.append(obs)
            act_buf.append(action)
            logp_buf.append(logp)
            rew_buf.append(r_zeroth)
            cost_buf.append(c_first)
            val_r_buf.append(vr)
            val_c_buf.append(vc)
            done_buf.append(float(done))

            current_ep_r += r_zeroth
            current_ep_c += c_first

            if done:
                episode_rewards.append(current_ep_r)
                episode_costs.append(current_ep_c)
                current_ep_r = 0.0
                current_ep_c = 0.0
                obs, info = self.env.reset()
            else:
                obs = next_obs

        with torch.no_grad():
            last_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, _, _, last_vr, last_vc = self.network.get_action_and_value(last_obs_t)
            next_vr = last_vr.item()
            next_vc = last_vc.item()

        obs_arr = np.array(obs_buf, dtype=np.float32)
        act_arr = np.array(act_buf, dtype=np.float32)
        logp_arr = np.array(logp_buf, dtype=np.float32)
        rew_arr = np.array(rew_buf, dtype=np.float32)
        cost_arr = np.array(cost_buf, dtype=np.float32)
        val_r_arr = np.array(val_r_buf, dtype=np.float32)
        val_c_arr = np.array(val_c_buf, dtype=np.float32)
        done_arr = np.array(done_buf, dtype=np.float32)

        adv_r, ret_r = self.compute_gae(rew_arr, val_r_arr, done_arr, next_vr)
        adv_c, ret_c = self.compute_gae(cost_arr, val_c_arr, done_arr, next_vc)

        adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
        adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)

        adv_net = adv_r - self.lambda_multiplier * adv_c

        obs_tensor = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        act_tensor = torch.as_tensor(act_arr, dtype=torch.float32, device=self.device)
        old_logp_tensor = torch.as_tensor(logp_arr, dtype=torch.float32, device=self.device)
        adv_net_tensor = torch.as_tensor(adv_net, dtype=torch.float32, device=self.device)
        ret_r_tensor = torch.as_tensor(ret_r, dtype=torch.float32, device=self.device)
        ret_c_tensor = torch.as_tensor(ret_c, dtype=torch.float32, device=self.device)

        self.network.train()
        dataset_size = len(obs_buf)
        indices = np.arange(dataset_size)

        for _ in range(ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]

                b_obs = obs_tensor[batch_idx]
                b_act = act_tensor[batch_idx]
                b_old_logp = old_logp_tensor[batch_idx]
                b_adv = adv_net_tensor[batch_idx]
                b_ret_r = ret_r_tensor[batch_idx]
                b_ret_c = ret_c_tensor[batch_idx]

                _, new_logp, entropy, new_vr, new_vc = self.network.get_action_and_value(
                    b_obs, b_act
                )

                ratio = torch.exp(new_logp - b_old_logp)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                v_r_loss = 0.5 * ((new_vr - b_ret_r) ** 2).mean()
                v_c_loss = 0.5 * ((new_vc - b_ret_c) ** 2).mean()
                critic_loss = self.value_coef * v_r_loss + self.cost_value_coef * v_c_loss

                total_loss = policy_loss + critic_loss - self.entropy_coef * entropy.mean()

                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()

        mean_step_cost = float(np.mean(cost_arr))
        cost_violation = mean_step_cost - self.cost_limit
        self.lambda_multiplier = max(
            0.0, float(self.lambda_multiplier + self.lr_dual * cost_violation)
        )

        return {
            "mean_batch_reward": float(np.mean(rew_arr)),
            "mean_batch_cost": mean_step_cost,
            "lambda_multiplier": float(self.lambda_multiplier),
            "episodes_completed": len(episode_rewards),
            "mean_episode_reward": float(np.mean(episode_rewards)) if episode_rewards else float(np.sum(rew_arr)),
        }
