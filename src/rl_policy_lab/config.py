"""Environment specifications, RL hyperparameters, and project paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ASSETS_DIR = PROJECT_ROOT / "assets"


@dataclass(frozen=True)
class EnvSpec:
    """Metadata for a supported Gymnasium control environment."""

    env_id: str
    obs_dim: int
    act_dim: int
    obs_names: tuple[str, ...]
    action_names: tuple[str, ...]
    solved_return: float
    max_episode_steps: int


ENV_SPECS: dict[str, EnvSpec] = {
    "CartPole-v1": EnvSpec(
        env_id="CartPole-v1",
        obs_dim=4,
        act_dim=2,
        obs_names=("cart_position", "cart_velocity", "pole_angle_rad", "pole_angular_velocity"),
        action_names=("Push Left", "Push Right"),
        solved_return=475.0,
        max_episode_steps=500,
    ),
    "Acrobot-v1": EnvSpec(
        env_id="Acrobot-v1",
        obs_dim=6,
        act_dim=3,
        obs_names=("cos_theta1", "sin_theta1", "cos_theta2", "sin_theta2", "vel_theta1", "vel_theta2"),
        action_names=("Torque -1", "Torque 0", "Torque +1"),
        solved_return=-100.0,
        max_episode_steps=500,
    ),
}


@dataclass(frozen=True)
class DQNConfig:
    """Hyperparameters for DQN and Double+Dueling DQN."""

    total_timesteps: int = 24_000
    learning_rate: float = 1e-3
    gamma: float = 0.99
    buffer_size: int = 30_000
    batch_size: int = 64
    learning_starts: int = 1_000
    train_frequency: int = 2
    tau: float = 0.015
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.45
    hidden_dim: int = 128
    eval_interval: int = 4_000
    eval_episodes: int = 5


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for Proximal Policy Optimization with GAE."""

    total_timesteps: int = 24_000
    rollout_steps: int = 1_024
    learning_rate: float = 2.5e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    ent_coef: float = 0.01
    vf_coef: float = 0.50
    max_grad_norm: float = 0.50
    update_epochs: int = 8
    minibatch_size: int = 64
    hidden_dim: int = 128
    eval_interval: int = 4_000
    eval_episodes: int = 5
