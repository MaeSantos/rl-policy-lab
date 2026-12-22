"""FastAPI policy inference and live rollout service for trained RL agents."""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rl_policy_lab.benchmark import load_policy_checkpoint
from rl_policy_lab.config import ARTIFACTS_DIR, ENV_SPECS
from rl_policy_lab.export_onnx import create_ort_session
from rl_policy_lab.rollout import infer_policy_step, run_episode_rollout


class ActRequest(BaseModel):
    env_id: Literal["CartPole-v1", "Acrobot-v1"] = "CartPole-v1"
    algorithm: Literal["ppo", "dueling_double_dqn", "dqn"] = "ppo"
    observation: list[float] = Field(..., min_length=4, max_length=6)
    runtime: Literal["pytorch", "onnx_fp32"] = "pytorch"


class ActResponse(BaseModel):
    env_id: str
    algorithm: str
    runtime: str
    action: int
    action_name: str
    action_scores: dict[str, float]
    state_value: float
    inference_us: float


class RolloutRequest(BaseModel):
    env_id: Literal["CartPole-v1", "Acrobot-v1"] = "CartPole-v1"
    algorithm: Literal["ppo", "dueling_double_dqn", "dqn", "random"] = "ppo"
    seed: int = Field(default=42, ge=0, le=100_000)
    disturbance_std: float = Field(default=0.0, ge=0.0, le=0.5)


@lru_cache(maxsize=8)
def _get_policy(env_id: str, algorithm: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    artifact_dir = Path(os.getenv("RL_LAB_ARTIFACT_DIR", str(ARTIFACTS_DIR)))
    return load_policy_checkpoint(env_id=env_id, algorithm=algorithm, artifact_dir=artifact_dir)


@lru_cache(maxsize=1)
def _get_cartpole_onnx() -> ort.InferenceSession | None:
    artifact_dir = Path(os.getenv("RL_LAB_ARTIFACT_DIR", str(ARTIFACTS_DIR)))
    onnx_path = artifact_dir / "cartpole_champion.onnx"
    if not onnx_path.exists():
        return None
    return create_ort_session(onnx_path)


def clear_policy_cache() -> None:
    """Clear cached policy checkpoints and ONNX sessions (useful in tests)."""
    _get_policy.cache_clear()
    _get_cartpole_onnx.cache_clear()


app = FastAPI(
    title="RL Policy Lab API",
    version="0.1.0",
    description=(
        "Deep Reinforcement Learning policy inference and live Gymnasium rollout API "
        "supporting PyTorch (DQN, Double+Dueling DQN, PPO) and ONNX Runtime."
    ),
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/policy-info")
def policy_info() -> dict[str, Any]:
    """List available trained checkpoints and ONNX policy status."""
    artifact_dir = Path(os.getenv("RL_LAB_ARTIFACT_DIR", str(ARTIFACTS_DIR)))
    available: list[dict[str, Any]] = []
    for env_id in ENV_SPECS:
        for alg in ("ppo", "dueling_double_dqn", "dqn"):
            try:
                _, meta = _get_policy(env_id, alg)
                available.append(
                    {
                        "env_id": env_id,
                        "algorithm": alg,
                        "final_eval_mean": meta.get("final_eval_mean"),
                        "steps_to_solve": meta.get("steps_to_solve"),
                    }
                )
            except FileNotFoundError:
                continue

    return {
        "available_policies": available,
        "onnx_cartpole_ready": (artifact_dir / "cartpole_champion.onnx").exists(),
    }


@app.post("/act", response_model=ActResponse)
def act(req: ActRequest) -> ActResponse:
    """Compute a single greedy control action, action scores, and state value V(s)."""
    spec = ENV_SPECS[req.env_id]
    if len(req.observation) != spec.obs_dim:
        raise HTTPException(
            status_code=422,
            detail=f"{req.env_id} requires {spec.obs_dim} observation features; got {len(req.observation)}.",
        )

    obs_np = np.asarray(req.observation, dtype=np.float32)

    if req.runtime == "onnx_fp32" and req.env_id == "CartPole-v1":
        ort_sess = _get_cartpole_onnx()
        if ort_sess is not None:
            t0 = time.perf_counter()
            scores_raw, val_raw = ort_sess.run(["action_scores", "state_value"], {"obs": obs_np[None, :]})
            elapsed_us = (time.perf_counter() - t0) * 1_000_000.0
            scores_vec = scores_raw[0]
            if req.algorithm == "ppo":
                scores_vec = F.softmax(torch.from_numpy(scores_vec), dim=-1).numpy()
            action = int(np.argmax(scores_vec))
            return ActResponse(
                env_id=req.env_id,
                algorithm=req.algorithm,
                runtime="onnx_fp32",
                action=action,
                action_name=spec.action_names[action],
                action_scores={
                    spec.action_names[i]: round(float(scores_vec[i]), 4) for i in range(spec.act_dim)
                },
                state_value=round(float(val_raw[0][0]), 4),
                inference_us=round(elapsed_us, 2),
            )

    try:
        model, _ = _get_policy(req.env_id, req.algorithm)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    t0 = time.perf_counter()
    action, scores_vec, state_val = infer_policy_step(req.algorithm, model, obs_np)
    elapsed_us = (time.perf_counter() - t0) * 1_000_000.0

    return ActResponse(
        env_id=req.env_id,
        algorithm=req.algorithm,
        runtime="pytorch",
        action=action,
        action_name=spec.action_names[action],
        action_scores={
            spec.action_names[i]: round(float(scores_vec[i]), 4) for i in range(spec.act_dim)
        },
        state_value=round(float(state_val), 4),
        inference_us=round(elapsed_us, 2),
    )


@app.post("/rollout")
def rollout(req: RolloutRequest) -> dict[str, Any]:
    """Run one live Gymnasium episode with optional observation disturbance."""
    model = None
    if req.algorithm != "random":
        try:
            model, _ = _get_policy(req.env_id, req.algorithm)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    res = run_episode_rollout(
        env_id=req.env_id,
        algorithm=req.algorithm,
        model=model,
        seed=req.seed,
        disturbance_std=req.disturbance_std,
        capture_frames=False,
    )
    return {
        "env_id": res["env_id"],
        "algorithm": res["algorithm"],
        "seed": res["seed"],
        "disturbance_std": res["disturbance_std"],
        "total_return": res["total_return"],
        "episode_length": res["episode_length"],
        "solved": res["solved"],
        "trace_preview": res["trace"][:25],
    }
