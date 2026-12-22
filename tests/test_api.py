"""Integration tests for FastAPI RL policy inference and live rollout endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rl_policy_lab.api import app, clear_policy_cache
from rl_policy_lab.benchmark import save_policy_checkpoint
from rl_policy_lab.config import PPOConfig
from rl_policy_lab.export_onnx import export_policy_to_onnx
from rl_policy_lab.ppo import train_ppo


def test_fastapi_act_and_rollout_endpoints(tmp_path: Path, monkeypatch) -> None:
    res = train_ppo(
        env_id="CartPole-v1",
        seed=7,
        config=PPOConfig(total_timesteps=256, rollout_steps=256, update_epochs=2, eval_interval=256, eval_episodes=2),
    )
    save_policy_checkpoint(res, tmp_path)
    export_policy_to_onnx("ppo", res.model, obs_dim=4, output_path=tmp_path / "cartpole_champion.onnx")

    monkeypatch.setenv("RL_LAB_ARTIFACT_DIR", str(tmp_path))
    clear_policy_cache()
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    info = client.get("/policy-info")
    assert info.status_code == 200
    assert info.json()["onnx_cartpole_ready"] is True

    for rt in ("pytorch", "onnx_fp32"):
        r_act = client.post(
            "/act",
            json={
                "env_id": "CartPole-v1",
                "algorithm": "ppo",
                "observation": [0.02, -0.1, 0.05, 0.2],
                "runtime": rt,
            },
        )
        assert r_act.status_code == 200
        body = r_act.json()
        assert body["runtime"] == rt
        assert body["action"] in {0, 1}
        assert len(body["action_scores"]) == 2

    r_roll = client.post(
        "/rollout",
        json={"env_id": "CartPole-v1", "algorithm": "ppo", "seed": 42, "disturbance_std": 0.01},
    )
    assert r_roll.status_code == 200
    assert r_roll.json()["episode_length"] > 0
    clear_policy_cache()
