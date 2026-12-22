"""Policy inference, live episode rollouts, disturbance testing, and comparison GIF rendering."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from rl_policy_lab.config import ENV_SPECS

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


@torch.no_grad()
def infer_policy_step(
    algorithm: str,
    model: nn.Module,
    obs: np.ndarray,
) -> tuple[int, np.ndarray, float]:
    """Compute (greedy_action, action_probabilities_or_q, state_value) for one observation."""
    model.eval()
    obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
    if algorithm == "ppo":
        logits, val = model(obs_t)
        probs = F.softmax(logits, dim=-1).numpy()[0]
        return int(torch.argmax(logits, dim=-1).item()), probs, float(val.item())

    q_vals = model(obs_t)
    val = model.state_value(obs_t)  # type: ignore[operator]
    q_np = q_vals.numpy()[0]
    return int(np.argmax(q_np)), q_np, float(val.item())


def run_episode_rollout(
    env_id: str,
    algorithm: str,
    model: nn.Module | None,
    seed: int = 42,
    disturbance_std: float = 0.0,
    capture_frames: bool = False,
    frame_stride: int = 2,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run one Gymnasium episode and record full state, action, value, and optional RGB frame trace."""
    spec = ENV_SPECS[env_id]
    render_mode = "rgb_array" if capture_frames else None
    env = gym.make(env_id, render_mode=render_mode)
    rng = np.random.default_rng(seed)

    obs, _ = env.reset(seed=seed)
    steps_limit = max_steps if max_steps is not None else spec.max_episode_steps

    trace: list[dict[str, Any]] = []
    frames: list[np.ndarray] = []
    total_return = 0.0

    try:
        for step_idx in range(steps_limit):
            obs_arr = np.asarray(obs, dtype=np.float32)
            # Optional observation noise / wind disturbance to test policy robustness
            noisy_obs = (
                obs_arr + rng.normal(0.0, disturbance_std, size=obs_arr.shape).astype(np.float32)
                if disturbance_std > 0.0
                else obs_arr
            )

            if model is None or algorithm == "random":
                action = int(rng.integers(0, spec.act_dim))
                scores = np.full(spec.act_dim, 1.0 / spec.act_dim, dtype=np.float32)
                state_val = 0.0
            else:
                action, scores, state_val = infer_policy_step(algorithm, model, noisy_obs)

            if capture_frames and (step_idx % frame_stride == 0):
                frame = env.render()
                if frame is not None:
                    frames.append(np.asarray(frame, dtype=np.uint8))

            next_obs, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)

            row: dict[str, Any] = {
                "step": step_idx,
                "action": action,
                "action_name": spec.action_names[action],
                "reward": float(reward),
                "cumulative_return": round(total_return, 2),
                "state_value": round(state_val, 3),
                "scores": [round(float(s), 4) for s in scores],
            }
            for i, name in enumerate(spec.obs_names):
                row[name] = round(float(obs_arr[i]), 4)
            trace.append(row)

            obs = next_obs
            if terminated or truncated:
                if capture_frames:
                    last_frame = env.render()
                    if last_frame is not None:
                        frames.append(np.asarray(last_frame, dtype=np.uint8))
                break
    finally:
        env.close()

    return {
        "env_id": env_id,
        "algorithm": algorithm,
        "seed": seed,
        "disturbance_std": disturbance_std,
        "total_return": round(total_return, 2),
        "episode_length": len(trace),
        "solved": total_return >= spec.solved_return,
        "trace": trace,
        "frames": frames,
    }


def _annotate_frame(frame: np.ndarray, header: str, accent_rgb: tuple[int, int, int]) -> Image.Image:
    im = Image.fromarray(frame).resize((360, 240), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (360, 276), (18, 24, 38))
    canvas.paste(im, (0, 36))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, 360, 4], fill=accent_rgb)
    draw.text((12, 12), header, fill=(241, 245, 249))
    return canvas


def render_comparison_gif(
    env_id: str,
    trained_algorithm: str,
    trained_model: nn.Module,
    output_path: Path,
    seed: int = 42,
    max_gif_frames: int = 110,
) -> Path:
    """Create a side-by-side animated GIF comparing a Random Policy vs. the Trained RL Policy."""
    rand_res = run_episode_rollout(
        env_id=env_id,
        algorithm="random",
        model=None,
        seed=seed,
        capture_frames=True,
        frame_stride=1,
    )
    trained_res = run_episode_rollout(
        env_id=env_id,
        algorithm=trained_algorithm,
        model=trained_model,
        seed=seed,
        capture_frames=True,
        frame_stride=3,
    )

    r_frames = rand_res["frames"]
    t_frames = trained_res["frames"][:max_gif_frames]
    if not r_frames or not t_frames:
        raise RuntimeError("No frames captured for comparison GIF.")

    n_frames = len(t_frames)
    combined: list[Image.Image] = []
    for idx in range(n_frames):
        r_idx = min(idx, len(r_frames) - 1)
        r_done = idx >= len(r_frames) - 1
        r_label = (
            f"Random Policy  |  FAILED ({rand_res['episode_length']} steps)"
            if r_done
            else f"Random Policy  |  Step {r_idx + 1}"
        )
        t_step = min((idx + 1) * 3, trained_res["episode_length"])
        t_label = f"Trained {trained_algorithm.upper()}  |  Step {t_step} / {trained_res['episode_length']}"

        left = _annotate_frame(r_frames[r_idx], r_label, (220, 38, 38))
        right = _annotate_frame(t_frames[idx], t_label, (15, 118, 110))

        pair = Image.new("RGB", (732, 276), (11, 15, 25))
        pair.paste(left, (0, 0))
        pair.paste(right, (372, 0))
        combined.append(pair)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined[0].save(
        output_path,
        save_all=True,
        append_images=combined[1:],
        duration=55,
        loop=0,
        optimize=True,
    )
    return output_path
