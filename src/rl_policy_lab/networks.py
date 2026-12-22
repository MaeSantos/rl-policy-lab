"""PyTorch Q-networks, Dueling Q-networks, and Actor-Critic policy networks."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _ortho_init(layer: nn.Linear, gain: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class QNetwork(nn.Module):
    """Standard MLP Q-value approximator for vanilla DQN."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim, act_dim), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def state_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward(obs).max(dim=-1).values


class DuelingQNetwork(nn.Module):
    """Dueling Q-Network separating state value V(s) and action advantage A(s, a)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim // 2, 1), gain=1.0),
        )
        self.advantage_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim // 2, act_dim), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.encoder(obs)
        values = self.value_head(features)
        advantages = self.advantage_head(features)
        return values + (advantages - advantages.mean(dim=-1, keepdim=True))

    def state_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.encoder(obs)).squeeze(-1)


class ActorCritic(nn.Module):
    """Separate-trunk Actor-Critic network with Tanh activations for PPO."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, act_dim), gain=0.01),
        )
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def state_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


class PolicyExportWrapper(nn.Module):
    """Unified inference module outputting (action_scores, state_value) for ONNX export."""

    def __init__(self, algorithm: str, network: nn.Module) -> None:
        super().__init__()
        self.algorithm = algorithm
        self.network = network

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.algorithm == "ppo":
            logits, value = self.network(obs)
            return logits, value.unsqueeze(-1)
        q_vals = self.network(obs)
        val = self.network.state_value(obs).unsqueeze(-1)  # type: ignore[operator]
        return q_vals, val


def build_network(algorithm: str, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> nn.Module:
    """Instantiate the PyTorch network corresponding to an RL algorithm."""
    if algorithm == "dqn":
        return QNetwork(obs_dim, act_dim, hidden_dim)
    if algorithm == "dueling_double_dqn":
        return DuelingQNetwork(obs_dim, act_dim, hidden_dim)
    if algorithm == "ppo":
        return ActorCritic(obs_dim, act_dim, hidden_dim)
    raise ValueError(f"Unsupported algorithm '{algorithm}'.")
