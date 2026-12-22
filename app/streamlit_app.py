"""Interactive Streamlit Deep RL Arena, Phase-Space Policy Inspector, and ONNX Benchmark UI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

from rl_policy_lab.benchmark import load_policy_checkpoint
from rl_policy_lab.config import ARTIFACTS_DIR, ASSETS_DIR, ENV_SPECS, FIGURES_DIR, REPORTS_DIR
from rl_policy_lab.rollout import run_episode_rollout

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

st.set_page_config(
    page_title="RL Policy Lab",
    layout="wide",
)


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_resource
def load_policy_cached(env_id: str, algorithm: str, mtime: float):
    _ = mtime
    return load_policy_checkpoint(env_id=env_id, algorithm=algorithm, artifact_dir=ARTIFACTS_DIR)


@st.cache_data
def load_benchmark_report(mtime: float) -> dict | None:
    _ = mtime
    p = REPORTS_DIR / "benchmark_report.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _available_algorithms(env_id: str) -> list[str]:
    slug = env_id.lower().replace("-", "_")
    found = [alg for alg in ("ppo", "dueling_double_dqn", "dqn") if (ARTIFACTS_DIR / f"{slug}_{alg}.pt").exists()]
    return found + ["random"]


def main() -> None:
    st.title("RL Policy Lab — Deep RL Benchmark & Policy Inspector")
    st.caption(
        "From-Scratch PyTorch DQN · Double+Dueling DQN · PPO (GAE) · Phase-Space Value Landscapes · ONNX Control Loop"
    )

    report = load_benchmark_report(_file_mtime(REPORTS_DIR / "benchmark_report.json"))
    if report is None:
        st.error("Benchmark report not found. Run `rl-lab benchmark` from the project root first.")
        return

    tab_sim, tab_bench, tab_phase, tab_onnx = st.tabs(
        [
            "Live Rollout Simulator",
            "Multi-Seed Benchmark",
            "Phase-Space Policy Inspector",
            "ONNX Control Latency",
        ]
    )

    with tab_sim:
        st.subheader("Interactive Episode Rollout & Robustness Test")
        col_ctrl, col_out = st.columns([0.9, 1.5], gap="large")

        with col_ctrl:
            env_id = st.selectbox("Gymnasium Environment", ["CartPole-v1", "Acrobot-v1"], index=0)
            alg_choices = _available_algorithms(env_id)
            algorithm = st.selectbox("Policy", alg_choices, index=0)
            seed = st.number_input("Episode Seed", min_value=0, max_value=9999, value=42, step=1)
            disturbance = st.slider(
                "Observation Noise / Disturbance (std)",
                min_value=0.0,
                max_value=0.15,
                value=0.0,
                step=0.01,
                format="%.2f",
            )

            gif_path = ASSETS_DIR / "cartpole_rollout.gif"
            if env_id == "CartPole-v1" and gif_path.exists():
                st.markdown("#### Side-by-Side Rollout Preview")
                st.image(str(gif_path), caption="Random vs Trained PPO on CartPole-v1", use_container_width=True)

        model = None
        if algorithm != "random":
            slug = env_id.lower().replace("-", "_")
            ckpt = ARTIFACTS_DIR / f"{slug}_{algorithm}.pt"
            model, _ = load_policy_cached(env_id, algorithm, _file_mtime(ckpt))

        res = run_episode_rollout(
            env_id=env_id,
            algorithm=algorithm,
            model=model,
            seed=int(seed),
            disturbance_std=float(disturbance),
            capture_frames=False,
        )
        trace_df = pd.DataFrame(res["trace"])

        with col_out:
            spec = ENV_SPECS[env_id]
            m1, m2, m3, m4 = st.columns([1.05, 1.0, 1.0, 1.1])
            m1.metric("Episode Return", f"{res['total_return']:.1f}")
            m2.metric("Episode Length", f"{res['episode_length']} steps")
            m3.metric("Solved Target", f"{spec.solved_return:.0f}")
            m4.metric("Status", "SOLVED" if res["solved"] else "NOT SOLVED")

            fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.0), dpi=130, sharex=True)
            if env_id == "CartPole-v1":
                axes[0].plot(trace_df["step"], np.degrees(trace_df["pole_angle_rad"]), color="#1E40AF", lw=1.8, label="Pole Angle (deg)")
                axes[0].axhline(12.0, color="#DC2626", linestyle="--", lw=1.0, alpha=0.7, label="Failure Bound (±12°)")
                axes[0].axhline(-12.0, color="#DC2626", linestyle="--", lw=1.0, alpha=0.7)
                axes[0].set_ylabel("Pole Angle (deg)")
                axes[0].set_title(f"{env_id} Trajectory — {algorithm} (seed={seed}, noise={disturbance:.2f})")
                axes[0].legend(loc="upper right", fontsize=8.0)
            else:
                axes[0].plot(trace_df["step"], trace_df["vel_theta1"], color="#1E40AF", lw=1.6, label="Joint 1 Vel")
                axes[0].plot(trace_df["step"], trace_df["vel_theta2"], color="#0F766E", lw=1.6, label="Joint 2 Vel")
                axes[0].set_ylabel("Angular Velocity")
                axes[0].set_title(f"{env_id} Swing-Up Trajectory — {algorithm}")
                axes[0].legend(loc="upper right", fontsize=8.0)

            axes[1].plot(trace_df["step"], trace_df["state_value"], color="#0F766E", lw=1.8)
            axes[1].set_xlabel("Episode Step")
            axes[1].set_ylabel("Estimated Value V(s)")
            axes[1].set_title("Critic / Value Estimate Across Episode")
            for ax in axes:
                ax.grid(True, linestyle="--", alpha=0.45)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)

            st.markdown("#### Action Distribution")
            action_counts = trace_df["action_name"].value_counts().rename_axis("Action").reset_index(name="Steps")
            st.dataframe(action_counts, hide_index=True, use_container_width=True)

    with tab_bench:
        st.subheader("Multi-Seed Algorithm Benchmark")
        for env_key, fig_name in [
            ("CartPole-v1", "cartpole_learning_curves.png"),
            ("Acrobot-v1", "acrobot_benchmark.png"),
        ]:
            env_rep = report["environments"].get(env_key)
            if not env_rep:
                continue
            st.markdown(f"#### {env_key} (Solved threshold: `{env_rep['solved_threshold']}`, steps: `{env_rep['total_timesteps']:,}`)")
            st.dataframe(pd.DataFrame(env_rep["summary"]), hide_index=True, use_container_width=True)
            p = FIGURES_DIR / fig_name
            if p.exists():
                st.image(str(p), caption=f"{env_key} Multi-Seed Learning Curves", use_container_width=True)

    with tab_phase:
        st.subheader("CartPole-v1 Interactive Phase-Space Policy & Value Landscape")
        p1, p2, p3 = st.columns(3)
        phase_alg = p1.selectbox("CartPole Policy", [a for a in _available_algorithms("CartPole-v1") if a != "random"], index=0)
        cart_pos = p2.slider("Cart Position x (m)", -1.5, 1.5, 0.0, step=0.1)
        cart_vel = p3.slider("Cart Velocity x_dot (m/s)", -1.5, 1.5, 0.0, step=0.1)

        ckpt = ARTIFACTS_DIR / f"cartpole_v1_{phase_alg}.pt"
        phase_model, _ = load_policy_cached("CartPole-v1", phase_alg, _file_mtime(ckpt))

        angles = np.linspace(-0.22, 0.22, 75, dtype=np.float32)
        ang_vels = np.linspace(-1.8, 1.8, 75, dtype=np.float32)
        aa, vv = np.meshgrid(angles, ang_vels)
        grid_obs = torch.from_numpy(
            np.stack([np.full_like(aa, cart_pos), np.full_like(aa, cart_vel), aa, vv], axis=-1).reshape(-1, 4)
        )
        with torch.no_grad():
            if phase_alg == "ppo":
                logits, vals = phase_model(grid_obs)
                p_right = F.softmax(logits, dim=-1)[:, 1].numpy().reshape(aa.shape)
                v_map = vals.numpy().reshape(aa.shape)
            else:
                q_vals = phase_model(grid_obs)
                p_right = F.softmax(q_vals, dim=-1)[:, 1].numpy().reshape(aa.shape)
                v_map = phase_model.state_value(grid_obs).numpy().reshape(aa.shape)

        fig_p, ax_p = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=130)
        c0 = ax_p[0].contourf(np.degrees(aa), vv, v_map, levels=22, cmap="viridis")
        fig_p.colorbar(c0, ax=ax_p[0], label="V(s)")
        ax_p[0].set_title(f"Value Function V(s) ({phase_alg})")
        ax_p[0].set_xlabel("Pole Angle (deg)")
        ax_p[0].set_ylabel("Pole Angular Velocity (rad/s)")

        c1 = ax_p[1].contourf(np.degrees(aa), vv, p_right, levels=22, cmap="RdBu_r", vmin=0.0, vmax=1.0)
        ax_p[1].contour(np.degrees(aa), vv, p_right, levels=[0.5], colors="black", linewidths=1.5, linestyles="--")
        fig_p.colorbar(c1, ax=ax_p[1], label="P(Push Right)")
        ax_p[1].set_title("Decision Boundary P(Push Right | s)")
        ax_p[1].set_xlabel("Pole Angle (deg)")
        ax_p[1].set_ylabel("Pole Angular Velocity (rad/s)")
        fig_p.tight_layout()
        st.pyplot(fig_p, clear_figure=True)

    with tab_onnx:
        st.subheader("Real-Time Control Loop Latency (PyTorch vs ONNX Runtime)")
        ob = report["onnx_benchmark"]
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Exported Policy", str(ob["algorithm"]))
        o2.metric("ONNX Speedup", f"{ob['speedup_vs_pytorch']:.2f}x")
        o3.metric("Action Agreement", f"{ob['action_agreement']:.1%}")
        o4.metric("Max Logit Diff", f"{ob['max_score_diff']:.2e}")

        st.dataframe(pd.DataFrame(ob["runtimes"]), hide_index=True, use_container_width=True)
        lat_fig = FIGURES_DIR / "onnx_policy_latency.png"
        if lat_fig.exists():
            st.image(str(lat_fig), caption="Single-State Inference Latency & Control Rate", use_container_width=True)


if __name__ == "__main__":
    main()
