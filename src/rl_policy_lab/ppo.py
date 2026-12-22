"""From-scratch PyTorch Proximal Policy Optimization (PPO) with GAE-lambda."""

from __future__ import annotations

import random
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from rl_policy_lab.config import ENV_SPECS, PPOConfig
from rl_policy_lab.dqn import RLTrainResult
from rl_policy_lab.networks import ActorCritic


@torch.no_grad()
def evaluate_ppo_policy(
    model: ActorCritic,
    env_id: str,
    n_episodes: int = 10,
    seed: int = 1000,
) -> tuple[float, float, float]:
    """Evaluate deterministic argmax actor policy, returning (mean_return, std_return, mean_value)."""
    model.eval()
    env = gym.make(env_id)
    returns: list[float] = []
    values: list[float] = []

    try:
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            ep_ret = 0.0
            while not done:
                obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
                logits, val = model(obs_t)
                values.append(float(val.item()))
                action = int(torch.argmax(logits, dim=1).item())
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_ret += float(reward)
                done = terminated or truncated
            returns.append(ep_ret)
    finally:
        env.close()

    return float(np.mean(returns)), float(np.std(returns)), float(np.mean(values))


def train_ppo(
    env_id: str,
    seed: int = 42,
    config: PPOConfig = PPOConfig(),
) -> RLTrainResult:
    """Train PPO with GAE-lambda, clipped surrogate loss, and linear LR annealing."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    spec = ENV_SPECS[env_id]
    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)

    model = ActorCritic(spec.obs_dim, spec.act_dim, config.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

    n_updates = max(1, config.total_timesteps // config.rollout_steps)
    T = config.rollout_steps

    obs_buf = np.zeros((T, spec.obs_dim), dtype=np.float32)
    act_buf = np.zeros(T, dtype=np.int64)
    logp_buf = np.zeros(T, dtype=np.float32)
    rew_buf = np.zeros(T, dtype=np.float32)
    term_buf = np.zeros(T, dtype=np.float32)
    val_buf = np.zeros(T, dtype=np.float32)

    eval_history: list[dict[str, float]] = []
    best_eval_mean = -float("inf")
    best_state: dict[str, Any] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    steps_to_solve: int | None = None
    global_step = 0
    next_eval_step = config.eval_interval

    try:
        for update in range(1, n_updates + 1):
            # Linear learning-rate annealing
            frac = 1.0 - (update - 1.0) / max(n_updates, 1)
            optimizer.param_groups[0]["lr"] = max(1e-5, frac * config.learning_rate)

            model.eval()
            for t in range(T):
                global_step += 1
                obs_arr = np.asarray(obs, dtype=np.float32)
                obs_buf[t] = obs_arr
                with torch.no_grad():
                    act_t, logp_t, _, val_t = model.get_action_and_value(
                        torch.from_numpy(obs_arr).unsqueeze(0)
                    )
                act = int(act_t.item())
                act_buf[t] = act
                logp_buf[t] = float(logp_t.item())
                val_buf[t] = float(val_t.item())

                next_obs, reward, terminated, truncated, _ = env.step(act)
                rew_buf[t] = float(reward)
                term_buf[t] = float(terminated)

                # For truncated timeouts, bootstrap final value into reward so GAE stays unbiased
                if truncated and not terminated:
                    with torch.no_grad():
                        trunc_val = float(
                            model.state_value(
                                torch.from_numpy(np.asarray(next_obs, dtype=np.float32)).unsqueeze(0)
                            ).item()
                        )
                    rew_buf[t] += config.gamma * trunc_val
                    term_buf[t] = 1.0

                obs = next_obs
                if terminated or truncated:
                    obs, _ = env.reset()

            # Compute GAE-lambda advantages
            with torch.no_grad():
                next_val = float(
                    model.state_value(
                        torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
                    ).item()
                )

            advantages = np.zeros(T, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(T)):
                next_nonterminal = 1.0 - term_buf[t]
                next_v = next_val if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + config.gamma * next_v * next_nonterminal - val_buf[t]
                last_gae = delta + config.gamma * config.gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

            # PPO clipped surrogate updates
            b_obs = torch.from_numpy(obs_buf)
            b_act = torch.from_numpy(act_buf)
            b_logp = torch.from_numpy(logp_buf)
            b_adv = torch.from_numpy(advantages)
            b_ret = torch.from_numpy(returns)

            model.train()
            indices = np.arange(T)
            last_entropy = 0.0
            for _ in range(config.update_epochs):
                rng.shuffle(indices)
                for start in range(0, T, config.minibatch_size):
                    mb = indices[start : start + config.minibatch_size]
                    _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb], b_act[mb])
                    log_ratio = new_logp - b_logp[mb]
                    ratio = torch.exp(log_ratio)

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    ent_loss = entropy.mean()
                    last_entropy = float(ent_loss.item())

                    loss = pg_loss + config.vf_coef * v_loss - config.ent_coef * ent_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    optimizer.step()

            if global_step >= next_eval_step or update == n_updates:
                mean_ret, std_ret, mean_v = evaluate_ppo_policy(
                    model, env_id, n_episodes=config.eval_episodes, seed=5000 + seed * 100
                )
                eval_history.append(
                    {
                        "step": float(global_step),
                        "eval_return_mean": round(mean_ret, 2),
                        "eval_return_std": round(std_ret, 2),
                        "mean_value": round(mean_v, 2),
                        "entropy": round(last_entropy, 4),
                    }
                )
                if mean_ret >= best_eval_mean:
                    best_eval_mean = mean_ret
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if steps_to_solve is None and mean_ret >= spec.solved_return:
                    steps_to_solve = global_step
                while next_eval_step <= global_step:
                    next_eval_step += config.eval_interval
    finally:
        env.close()

    model.load_state_dict(best_state)
    final_mean, final_std, _ = evaluate_ppo_policy(model, env_id, n_episodes=20, seed=9000 + seed * 50)
    return RLTrainResult(
        algorithm="ppo",
        env_id=env_id,
        seed=seed,
        model=model.eval(),
        eval_history=eval_history,
        final_eval_mean=round(final_mean, 2),
        final_eval_std=round(final_std, 2),
        best_eval_mean=round(best_eval_mean, 2),
        steps_to_solve=steps_to_solve,
        solved=final_mean >= spec.solved_return or best_eval_mean >= spec.solved_return,
    )
