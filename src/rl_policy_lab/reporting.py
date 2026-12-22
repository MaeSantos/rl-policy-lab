"""Evaluation charts for multi-seed RL learning curves, phase-space policy landscapes, and ONNX latency."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_policy_lab.config import ENV_SPECS

ALG_COLORS = {
    "ppo": "#1E40AF",
    "dueling_double_dqn": "#0F766E",
    "dqn": "#D97706",
}

ALG_LABELS = {
    "ppo": "PPO (GAE)",
    "dueling_double_dqn": "Double+Dueling DQN",
    "dqn": "Vanilla DQN",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )


def plot_learning_curves(
    env_id: str,
    alg_seed_curves: dict[str, list[list[dict[str, float]]]],
    summary_rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot multi-seed mean +/- std evaluation return curves alongside final return comparison."""
    _apply_style()
    spec = ENV_SPECS[env_id]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160, gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax = axes[0]
    for alg, seed_runs in alg_seed_curves.items():
        if not seed_runs:
            continue
        common_steps = sorted({pt["step"] for run in seed_runs for pt in run})
        grid = np.asarray(common_steps, dtype=float)
        interp_matrix = []
        for run in seed_runs:
            xs = np.asarray([pt["step"] for pt in run], dtype=float)
            ys = np.asarray([pt["eval_return_mean"] for pt in run], dtype=float)
            interp_matrix.append(np.interp(grid, xs, ys))
        mat = np.vstack(interp_matrix)
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)

        color = ALG_COLORS.get(alg, "#334155")
        label = ALG_LABELS.get(alg, alg)
        ax.plot(grid / 1000.0, mean, color=color, lw=2.3, label=label)
        ax.fill_between(grid / 1000.0, mean - std, mean + std, color=color, alpha=0.16)

    ax.axhline(
        spec.solved_return,
        color="#DC2626",
        linestyle="--",
        lw=1.4,
        label=f"Solved Threshold ({spec.solved_return:.0f})",
    )
    ax.set_title(f"{env_id} — Multi-Seed Evaluation Return (Mean ± 1 SD)")
    ax.set_xlabel("Environment Steps (Thousands)")
    ax.set_ylabel("Deterministic Eval Return")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Bar chart of final evaluation return across algorithms
    ax2 = axes[1]
    algs = [r["algorithm"] for r in summary_rows]
    means = [r["mean_final_return"] for r in summary_rows]
    stds = [r["std_final_return"] for r in summary_rows]
    labels = [ALG_LABELS.get(a, a) for a in algs]
    colors = [ALG_COLORS.get(a, "#334155") for a in algs]

    bars = ax2.bar(labels, means, yerr=stds, capsize=5, color=colors, width=0.52, edgecolor="none")
    ax2.axhline(spec.solved_return, color="#DC2626", linestyle="--", lw=1.3)
    ax2.set_title(f"{env_id} — Final Eval Return (20 eps / seed)")
    ax2.set_ylabel("Mean Return")
    ax2.tick_params(axis="x", labelsize=8.2)
    if all(m < 0 for m in means):
        ax2.set_ylim(min(min(means) - 30.0, spec.solved_return - 15.0), 5.0)
    for bar, m in zip(bars, means, strict=False):
        if m >= 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                m + 18.0,
                f"{m:.1f}",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )
        else:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                m / 2.0,
                f"{m:.1f}",
                ha="center",
                va="center",
                color="white",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


@torch.no_grad()
def plot_cartpole_phase_space(
    algorithm: str,
    model: nn.Module,
    sample_trace: list[dict[str, Any]],
    output_path: Path,
    cart_pos: float = 0.0,
    cart_vel: float = 0.0,
) -> Path:
    """Plot 2D (pole_angle, angular_velocity) value landscape V(s) and action decision boundary."""
    _apply_style()
    model.eval()

    angles = np.linspace(-0.22, 0.22, 90, dtype=np.float32)
    ang_vels = np.linspace(-1.8, 1.8, 90, dtype=np.float32)
    aa, vv = np.meshgrid(angles, ang_vels)
    obs_grid = np.stack(
        [
            np.full_like(aa, cart_pos),
            np.full_like(aa, cart_vel),
            aa,
            vv,
        ],
        axis=-1,
    ).reshape(-1, 4)

    obs_t = torch.from_numpy(obs_grid)
    if algorithm == "ppo":
        logits, vals = model(obs_t)
        p_right = F.softmax(logits, dim=-1)[:, 1].numpy().reshape(aa.shape)
        v_map = vals.numpy().reshape(aa.shape)
        right_title = "Policy Action Probability P(Push Right | s)"
    else:
        q_vals = model(obs_t)
        p_right = F.softmax(q_vals, dim=-1)[:, 1].numpy().reshape(aa.shape)
        v_map = model.state_value(obs_t).numpy().reshape(aa.shape)  # type: ignore[operator]
        right_title = "Softmax Q-Preference P(Push Right | s)"

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)

    c0 = axes[0].contourf(np.degrees(aa), vv, v_map, levels=24, cmap="viridis")
    fig.colorbar(c0, ax=axes[0], label="Estimated State Value V(s)")
    axes[0].set_title(f"Value Function Landscape V(s) — {ALG_LABELS.get(algorithm, algorithm)}")
    axes[0].set_xlabel("Pole Angle (degrees)")
    axes[0].set_ylabel("Pole Angular Velocity (rad/s)")
    axes[0].grid(False)

    c1 = axes[1].contourf(np.degrees(aa), vv, p_right, levels=24, cmap="RdBu_r", vmin=0.0, vmax=1.0)
    axes[1].contour(np.degrees(aa), vv, p_right, levels=[0.5], colors="black", linewidths=1.5, linestyles="--")
    fig.colorbar(c1, ax=axes[1], label="P(Push Right)")
    axes[1].set_title(right_title)
    axes[1].set_xlabel("Pole Angle (degrees)")
    axes[1].set_ylabel("Pole Angular Velocity (rad/s)")
    axes[1].grid(False)

    if sample_trace:
        traj_deg = np.degrees([row["pole_angle_rad"] for row in sample_trace])
        traj_vel = [row["pole_angular_velocity"] for row in sample_trace]
        for ax in axes:
            ax.plot(traj_deg, traj_vel, color="white", lw=1.4, alpha=0.9, label="Live Episode Trajectory")
            ax.scatter([traj_deg[0]], [traj_vel[0]], color="#FACC15", edgecolor="black", s=45, zorder=5, label="Start")
            ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle(
        f"CartPole-v1 Phase-Space Policy Inspection (x = {cart_pos:.2f}, x_dot = {cart_vel:.2f})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_onnx_policy_latency(onnx_bench: dict[str, Any], output_path: Path) -> Path:
    """Plot PyTorch FP32 vs ONNX Runtime FP32 single-step control latency and control frequency."""
    _apply_style()
    rts = onnx_bench["runtimes"]
    names = [r["runtime"] for r in rts]
    p50 = [r["step_p50_us"] for r in rts]
    p95 = [r["step_p95_us"] for r in rts]
    khz = [r["control_freq_hz"] / 1000.0 for r in rts]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    x = np.arange(len(names))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, p50, width=w, color="#1E40AF", label="p50 Latency (µs)")
    b2 = axes[0].bar(x + w / 2, p95, width=w, color="#0F766E", label="p95 Latency (µs)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Single-Step Latency (µs)")
    axes[0].set_title("Single-State Inference Latency (Lower is Better)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    for b, val in zip(b1, p50, strict=False):
        axes[0].text(b.get_x() + b.get_width() / 2, val + max(p95) * 0.02, f"{val:.1f}", ha="center", fontsize=8.5)
    for b, val in zip(b2, p95, strict=False):
        axes[0].text(b.get_x() + b.get_width() / 2, val + max(p95) * 0.02, f"{val:.1f}", ha="center", fontsize=8.5)
    axes[0].set_ylim(0, max(p95) * 1.2)

    bars = axes[1].bar(names, khz, color=["#64748B", "#0F766E"], width=0.5)
    axes[1].set_ylabel("Effective Control Rate (kHz)")
    axes[1].set_title(f"Real-Time Control Throughput ({onnx_bench['speedup_vs_pytorch']:.2f}x ONNX Speedup)")
    for b, val in zip(bars, khz, strict=False):
        axes[1].text(b.get_x() + b.get_width() / 2, val + max(khz) * 0.025, f"{val:.1f} kHz", ha="center", fontsize=9.0, fontweight="bold")
    axes[1].set_ylim(0, max(khz) * 1.2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
