"""From-scratch PyTorch DQN and Double+Dueling DQN implementations."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_policy_lab.config import ENV_SPECS, DQNConfig
from rl_policy_lab.networks import DuelingQNetwork, QNetwork


class ReplayBuffer:
    """Fixed-capacity circular experience replay buffer stored in contiguous NumPy arrays."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.from_numpy(self.obs[idx]),
            "actions": torch.from_numpy(self.actions[idx]),
            "rewards": torch.from_numpy(self.rewards[idx]),
            "next_obs": torch.from_numpy(self.next_obs[idx]),
            "dones": torch.from_numpy(self.dones[idx]),
        }


@dataclass
class RLTrainResult:
    """Result returned by training an RL agent on one seed."""

    algorithm: str
    env_id: str
    seed: int
    model: nn.Module
    eval_history: list[dict[str, float]]
    final_eval_mean: float
    final_eval_std: float
    best_eval_mean: float
    steps_to_solve: int | None
    solved: bool


@torch.no_grad()
def evaluate_q_policy(
    model: nn.Module,
    env_id: str,
    n_episodes: int = 10,
    seed: int = 1000,
) -> tuple[float, float, float]:
    """Evaluate greedy Q-policy deterministically, returning (mean_return, std_return, mean_max_q)."""
    model.eval()
    env = gym.make(env_id)
    returns: list[float] = []
    max_qs: list[float] = []

    try:
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            ep_ret = 0.0
            while not done:
                obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
                q_vals = model(obs_t)
                max_qs.append(float(q_vals.max().item()))
                action = int(torch.argmax(q_vals, dim=1).item())
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_ret += float(reward)
                done = terminated or truncated
            returns.append(ep_ret)
    finally:
        env.close()

    return float(np.mean(returns)), float(np.std(returns)), float(np.mean(max_qs))


def train_dqn(
    env_id: str,
    double_dueling: bool = False,
    seed: int = 42,
    config: DQNConfig = DQNConfig(),
) -> RLTrainResult:
    """Train vanilla DQN or Double+Dueling DQN on a discrete-action Gymnasium environment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    spec = ENV_SPECS[env_id]
    alg_name = "dueling_double_dqn" if double_dueling else "dqn"

    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)

    net_cls: type[nn.Module] = DuelingQNetwork if double_dueling else QNetwork
    online = net_cls(spec.obs_dim, spec.act_dim, config.hidden_dim)
    target = net_cls(spec.obs_dim, spec.act_dim, config.hidden_dim)
    target.load_state_dict(online.state_dict())

    optimizer = torch.optim.Adam(online.parameters(), lr=config.learning_rate)
    buffer = ReplayBuffer(config.buffer_size, spec.obs_dim)

    eval_history: list[dict[str, float]] = []
    best_eval_mean = -float("inf")
    best_state: dict[str, Any] = {k: v.detach().clone() for k, v in online.state_dict().items()}
    steps_to_solve: int | None = None

    decay_steps = max(1, int(config.total_timesteps * config.eps_decay_fraction))

    try:
        for step in range(1, config.total_timesteps + 1):
            frac = min(1.0, step / decay_steps)
            eps = config.eps_start + frac * (config.eps_end - config.eps_start)

            if rng.random() < eps:
                action = int(rng.integers(0, spec.act_dim))
            else:
                with torch.no_grad():
                    obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
                    action = int(torch.argmax(online(obs_t), dim=1).item())

            next_obs, reward, terminated, truncated, _ = env.step(action)
            # Only bootstrap-terminate on true terminal states, not time-limit truncation
            buffer.add(
                np.asarray(obs, dtype=np.float32),
                action,
                float(reward),
                np.asarray(next_obs, dtype=np.float32),
                done=bool(terminated),
            )
            obs = next_obs
            if terminated or truncated:
                obs, _ = env.reset()

            if step >= config.learning_starts and step % config.train_frequency == 0:
                online.train()
                batch = buffer.sample(config.batch_size, rng)
                q_pred = online(batch["obs"]).gather(1, batch["actions"].unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    if double_dueling:
                        next_actions = online(batch["next_obs"]).argmax(dim=1, keepdim=True)
                        next_q = target(batch["next_obs"]).gather(1, next_actions).squeeze(1)
                    else:
                        next_q = target(batch["next_obs"]).max(dim=1).values
                    td_target = batch["rewards"] + config.gamma * (1.0 - batch["dones"]) * next_q

                loss = F.smooth_l1_loss(q_pred, td_target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), max_norm=10.0)
                optimizer.step()

                # Soft Polyak target network update
                with torch.no_grad():
                    for p_t, p_o in zip(target.parameters(), online.parameters(), strict=True):
                        p_t.data.mul_(1.0 - config.tau).add_(config.tau * p_o.data)

            if step % config.eval_interval == 0 or step == config.total_timesteps:
                mean_ret, std_ret, mean_q = evaluate_q_policy(
                    online, env_id, n_episodes=config.eval_episodes, seed=5000 + seed * 100
                )
                eval_history.append(
                    {
                        "step": float(step),
                        "eval_return_mean": round(mean_ret, 2),
                        "eval_return_std": round(std_ret, 2),
                        "mean_max_q": round(mean_q, 2),
                        "epsilon": round(eps, 3),
                    }
                )
                if mean_ret >= best_eval_mean:
                    best_eval_mean = mean_ret
                    best_state = {k: v.detach().clone() for k, v in online.state_dict().items()}
                if steps_to_solve is None and mean_ret >= spec.solved_return:
                    steps_to_solve = step
    finally:
        env.close()

    online.load_state_dict(best_state)
    final_mean, final_std, _ = evaluate_q_policy(online, env_id, n_episodes=20, seed=9000 + seed * 50)
    return RLTrainResult(
        algorithm=alg_name,
        env_id=env_id,
        seed=seed,
        model=online.eval(),
        eval_history=eval_history,
        final_eval_mean=round(final_mean, 2),
        final_eval_std=round(final_std, 2),
        best_eval_mean=round(best_eval_mean, 2),
        steps_to_solve=steps_to_solve,
        solved=final_mean >= spec.solved_return or best_eval_mean >= spec.solved_return,
    )
