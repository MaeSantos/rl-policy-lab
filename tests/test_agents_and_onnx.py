"""Unit tests for RL networks, ReplayBuffer, mini training runs, rollouts, and ONNX parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rl_policy_lab.config import DQNConfig, PPOConfig
from rl_policy_lab.dqn import ReplayBuffer, train_dqn
from rl_policy_lab.export_onnx import benchmark_policy_runtimes, export_policy_to_onnx
from rl_policy_lab.networks import build_network
from rl_policy_lab.ppo import train_ppo
from rl_policy_lab.rollout import run_episode_rollout


@pytest.mark.parametrize("alg", ["dqn", "dueling_double_dqn", "ppo"])
def test_network_forward_and_state_value(alg: str) -> None:
    net = build_network(alg, obs_dim=4, act_dim=2, hidden_dim=32)
    x = torch.randn(5, 4)
    if alg == "ppo":
        logits, val = net(x)
        assert logits.shape == (5, 2)
        assert val.shape == (5,)
    else:
        q = net(x)
        assert q.shape == (5, 2)
        assert net.state_value(x).shape == (5,)


def test_replay_buffer_wraparound_and_sample() -> None:
    buf = ReplayBuffer(capacity=10, obs_dim=4)
    rng = np.random.default_rng(0)
    for i in range(15):
        buf.add(np.full(4, float(i)), i % 2, 1.0, np.full(4, float(i + 1)), i == 14)
    assert buf.size == 10
    batch = buf.sample(batch_size=4, rng=rng)
    assert batch["obs"].shape == (4, 4)
    assert batch["actions"].shape == (4,)


def test_mini_dqn_and_ppo_runs_and_onnx_parity(tmp_path: Path) -> None:
    dqn_res = train_dqn(
        env_id="CartPole-v1",
        double_dueling=True,
        seed=42,
        config=DQNConfig(total_timesteps=600, learning_starts=100, eval_interval=300, eval_episodes=2),
    )
    assert len(dqn_res.eval_history) >= 2

    ppo_res = train_ppo(
        env_id="CartPole-v1",
        seed=42,
        config=PPOConfig(total_timesteps=512, rollout_steps=256, update_epochs=2, eval_interval=256, eval_episodes=2),
    )
    assert len(ppo_res.eval_history) >= 1

    ckpt = tmp_path / "ppo.pt"
    torch.save({"state_dict": ppo_res.model.state_dict()}, ckpt)
    onnx_path = export_policy_to_onnx("ppo", ppo_res.model, obs_dim=4, output_path=tmp_path / "ppo.onnx")
    bench = benchmark_policy_runtimes("ppo", ppo_res.model, 4, ckpt, onnx_path, runs=20)

    assert bench["action_agreement"] == 1.0
    assert bench["max_score_diff"] < 1e-4

    roll = run_episode_rollout("CartPole-v1", "ppo", ppo_res.model, seed=1, disturbance_std=0.02)
    assert roll["episode_length"] > 0
    assert len(roll["trace"]) == roll["episode_length"]
