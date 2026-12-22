"""Multi-seed RL benchmark runner, checkpoint saver, ONNX exporter, and report generator."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from rl_policy_lab.config import (
    ARTIFACTS_DIR,
    ASSETS_DIR,
    ENV_SPECS,
    FIGURES_DIR,
    REPORTS_DIR,
    DQNConfig,
    PPOConfig,
)
from rl_policy_lab.dqn import RLTrainResult, train_dqn
from rl_policy_lab.export_onnx import benchmark_policy_runtimes, export_policy_to_onnx
from rl_policy_lab.networks import build_network
from rl_policy_lab.ppo import train_ppo
from rl_policy_lab.reporting import (
    plot_cartpole_phase_space,
    plot_learning_curves,
    plot_onnx_policy_latency,
)
from rl_policy_lab.rollout import render_comparison_gif, run_episode_rollout


def _ckpt_filename(env_id: str, algorithm: str) -> str:
    env_slug = env_id.lower().replace("-", "_")
    return f"{env_slug}_{algorithm}.pt"


def save_policy_checkpoint(result: RLTrainResult, artifact_dir: Path) -> Path:
    """Persist trained policy weights and metadata."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    spec = ENV_SPECS[result.env_id]
    path = artifact_dir / _ckpt_filename(result.env_id, result.algorithm)
    torch.save(
        {
            "env_id": result.env_id,
            "algorithm": result.algorithm,
            "obs_dim": spec.obs_dim,
            "act_dim": spec.act_dim,
            "hidden_dim": 128,
            "seed": result.seed,
            "final_eval_mean": result.final_eval_mean,
            "final_eval_std": result.final_eval_std,
            "steps_to_solve": result.steps_to_solve,
            "state_dict": result.model.state_dict(),
            "trained_at_utc": datetime.now(UTC).isoformat(),
        },
        path,
    )
    return path


def load_policy_checkpoint(
    env_id: str,
    algorithm: str,
    artifact_dir: Path = ARTIFACTS_DIR,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load saved PyTorch policy network and metadata."""
    path = artifact_dir / _ckpt_filename(env_id, algorithm)
    if not path.exists():
        raise FileNotFoundError(f"Policy checkpoint not found at {path}. Run `rl-lab benchmark` first.")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_network(
        algorithm=str(payload["algorithm"]),
        obs_dim=int(payload["obs_dim"]),
        act_dim=int(payload["act_dim"]),
        hidden_dim=int(payload.get("hidden_dim", 128)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def _run_env_benchmark(
    env_id: str,
    algorithms: tuple[str, ...],
    seeds: tuple[int, ...],
    total_timesteps: int,
    artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, RLTrainResult], dict[str, list[list[dict[str, float]]]]]:
    alg_seed_curves: dict[str, list[list[dict[str, float]]]] = {}
    best_per_alg: dict[str, RLTrainResult] = {}
    summary_rows: list[dict[str, Any]] = []

    for alg in algorithms:
        runs: list[RLTrainResult] = []
        alg_seed_curves[alg] = []
        for seed in seeds:
            if alg == "dqn":
                res = train_dqn(
                    env_id=env_id,
                    double_dueling=False,
                    seed=seed,
                    config=DQNConfig(total_timesteps=total_timesteps),
                )
            elif alg == "dueling_double_dqn":
                res = train_dqn(
                    env_id=env_id,
                    double_dueling=True,
                    seed=seed,
                    config=DQNConfig(total_timesteps=total_timesteps),
                )
            elif alg == "ppo":
                res = train_ppo(
                    env_id=env_id,
                    seed=seed,
                    config=PPOConfig(total_timesteps=total_timesteps),
                )
            else:
                raise ValueError(f"Unknown algorithm: {alg}")

            runs.append(res)
            alg_seed_curves[alg].append(res.eval_history)
            print(
                f"[{env_id} | {alg:<18} | seed={seed:<3}] "
                f"final_eval={res.final_eval_mean:>6.1f} +/- {res.final_eval_std:<5.1f} | "
                f"steps_to_solve={res.steps_to_solve}",
                flush=True,
            )

        best_run = max(runs, key=lambda r: r.final_eval_mean)
        best_per_alg[alg] = best_run
        save_policy_checkpoint(best_run, artifact_dir)

        final_means = [r.final_eval_mean for r in runs]
        solve_steps = [r.steps_to_solve for r in runs if r.steps_to_solve is not None]
        summary_rows.append(
            {
                "env_id": env_id,
                "algorithm": alg,
                "seeds": list(seeds),
                "mean_final_return": round(float(np.mean(final_means)), 2),
                "std_final_return": round(float(np.std(final_means)), 2),
                "best_seed_return": round(float(np.max(final_means)), 2),
                "solve_rate": round(float(np.mean([r.solved for r in runs])), 2),
                "mean_steps_to_solve": int(round(float(np.mean(solve_steps)))) if solve_steps else None,
            }
        )

    summary_rows.sort(key=lambda r: r["mean_final_return"], reverse=True)
    return (
        {
            "env_id": env_id,
            "solved_threshold": ENV_SPECS[env_id].solved_return,
            "total_timesteps": total_timesteps,
            "summary": summary_rows,
        },
        best_per_alg,
        alg_seed_curves,
    )


def run_full_benchmark(
    seeds: tuple[int, ...] = (42, 7, 123),
    cartpole_steps: int = 45_000,
    acrobot_steps: int = 40_000,
    artifact_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    assets_dir: Path = ASSETS_DIR,
    generate_plots: bool = True,
    generate_gif: bool = True,
) -> dict[str, Any]:
    """Run complete multi-seed RL benchmark on CartPole-v1 & Acrobot-v1, export ONNX, and plot."""
    cp_report, cp_best, cp_curves = _run_env_benchmark(
        env_id="CartPole-v1",
        algorithms=("dqn", "dueling_double_dqn", "ppo"),
        seeds=seeds,
        total_timesteps=cartpole_steps,
        artifact_dir=artifact_dir,
    )

    acrobot_seeds = seeds[:2] if len(seeds) >= 2 else seeds
    ac_report, _ac_best, ac_curves = _run_env_benchmark(
        env_id="Acrobot-v1",
        algorithms=("dueling_double_dqn", "ppo"),
        seeds=acrobot_seeds,
        total_timesteps=acrobot_steps,
        artifact_dir=artifact_dir,
    )

    # Select CartPole champion (prefer PPO on ties for smooth Actor-Critic V(s) + probabilities)
    cp_summary = cp_report["summary"]
    top_ret = cp_summary[0]["mean_final_return"]
    top_tied = [r for r in cp_summary if r["mean_final_return"] >= top_ret - 2.0]
    champ_alg = "ppo" if any(r["algorithm"] == "ppo" for r in top_tied) else str(cp_summary[0]["algorithm"])
    champ_res = cp_best[champ_alg]
    champ_ckpt = artifact_dir / _ckpt_filename("CartPole-v1", champ_alg)

    # Export champion to ONNX FP32 and benchmark real-time control-loop latency
    onnx_path = export_policy_to_onnx(
        algorithm=champ_alg,
        model=champ_res.model,
        obs_dim=ENV_SPECS["CartPole-v1"].obs_dim,
        output_path=artifact_dir / "cartpole_champion.onnx",
    )
    onnx_bench = benchmark_policy_runtimes(
        algorithm=champ_alg,
        model=champ_res.model,
        obs_dim=ENV_SPECS["CartPole-v1"].obs_dim,
        ckpt_path=champ_ckpt,
        onnx_path=onnx_path,
    )

    # Sample rollout for phase-space trajectory overlay
    sample_rollout = run_episode_rollout(
        env_id="CartPole-v1",
        algorithm=champ_alg,
        model=champ_res.model,
        seed=42,
        capture_frames=False,
    )

    if generate_plots:
        plot_learning_curves(
            env_id="CartPole-v1",
            alg_seed_curves=cp_curves,
            summary_rows=cp_summary,
            output_path=figures_dir / "cartpole_learning_curves.png",
        )
        plot_learning_curves(
            env_id="Acrobot-v1",
            alg_seed_curves=ac_curves,
            summary_rows=ac_report["summary"],
            output_path=figures_dir / "acrobot_benchmark.png",
        )
        plot_cartpole_phase_space(
            algorithm=champ_alg,
            model=champ_res.model,
            sample_trace=sample_rollout["trace"],
            output_path=figures_dir / "phase_space_policy.png",
        )
        plot_onnx_policy_latency(
            onnx_bench=onnx_bench,
            output_path=figures_dir / "onnx_policy_latency.png",
        )

    if generate_gif:
        render_comparison_gif(
            env_id="CartPole-v1",
            trained_algorithm=champ_alg,
            trained_model=champ_res.model,
            output_path=assets_dir / "cartpole_rollout.gif",
            seed=42,
        )

    full_report: dict[str, Any] = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "cartpole_champion": champ_alg,
        "environments": {
            "CartPole-v1": cp_report,
            "Acrobot-v1": ac_report,
        },
        "onnx_benchmark": onnx_bench,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "benchmark_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    return full_report
