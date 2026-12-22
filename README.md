<p align="center">
  <img src="assets/banner.png" alt="RL Policy Lab" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-6366F1?style=flat-square" alt="Python 3.11+" />
  <a href="https://github.com/MaeSantos/rl-policy-lab/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/MaeSantos/rl-policy-lab/ci.yml?branch=main&style=flat-square&label=CI" alt="CI" />
  </a>
  <img src="https://img.shields.io/badge/license-MIT-E11D48?style=flat-square" alt="MIT License" />
  <img src="https://img.shields.io/badge/stack-PyTorch%20%7C%20Gymnasium%20%7C%20ONNX%20%7C%20Streamlit-1F2937?style=flat-square" alt="PyTorch | Gymnasium | ONNX | Streamlit" />
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#rollout-comparison">Rollout GIF</a> ·
  <a href="#multi-seed-benchmarks">Benchmarks</a> ·
  <a href="#phase-space-policy-analysis">Phase Space</a> ·
  <a href="#onnx-control-loop-latency">ONNX</a> ·
  <a href="#streamlit-app">Streamlit</a> ·
  <a href="#fastapi-service">API</a> ·
  <a href="#setup--usage">Setup</a>
</p>

> [!NOTE]
> From-scratch PyTorch implementations of Vanilla DQN, Double+Dueling DQN, and PPO with GAE-lambda evaluated across Gymnasium classic control tasks (`CartPole-v1` and `Acrobot-v1`). Includes multi-seed learning curves, 2D phase-space value and decision-boundary inspection, ONNX Runtime microsecond latency profiling, a FastAPI policy server, and a Streamlit rollout arena.

## Overview

- **Value-based agents ([`dqn.py`](src/rl_policy_lab/dqn.py)):** Experience replay buffer, Huber TD loss, soft Polyak target updates (`tau = 0.015`), linear epsilon decay, plus a Double+Dueling variant (`Q(s, a) = V(s) + A(s, a) - mean(A)`) decoupling action selection from target evaluation.
- **Policy-gradient agent ([`ppo.py`](src/rl_policy_lab/ppo.py)):** Separate-trunk Tanh Actor-Critic with orthogonal initialization, Generalized Advantage Estimation (`GAE-lambda = 0.95`), proper truncation value bootstrapping, clipped surrogate loss, entropy regularization, and linear learning-rate annealing.
- **Phase-space interpretability ([`reporting.py`](src/rl_policy_lab/reporting.py)):** Evaluates the learned Critic value landscape `V(s)` and Actor action probability `P(Push Right | s)` over the 2D `(pole_angle, angular_velocity)` state slice with live trajectories overlaid.
- **Real-time ONNX serving ([`export_onnx.py`](src/rl_policy_lab/export_onnx.py), [`api.py`](src/rl_policy_lab/api.py)):** Exports the trained policy to ONNX FP32, checks exact action agreement and logit parity, and benchmarks single-step CPU control latency in microseconds and kHz.

```mermaid
flowchart LR
    A["Gymnasium Envs (CartPole-v1 / Acrobot-v1)"] --> B["Multi-Seed Training (DQN / Double+Dueling / PPO)"]
    B --> C["Deterministic Eval (20 eps / seed)"]
    C --> D["Phase-Space V(s) & Policy Maps"]
    C --> E["ONNX FP32 Export & Latency Profile"]
    E --> F["FastAPI /act & /rollout"]
    D --> G["Streamlit Arena & Inspector"]
```

## Rollout Comparison

Side-by-side rollout on `CartPole-v1` (seed 42) comparing an untrained random policy against the trained PPO policy:

<p align="center">
  <img src="assets/cartpole_rollout.gif" alt="Random vs Trained PPO on CartPole-v1" width="760" />
</p>

## Multi-Seed Benchmarks

All agents were trained under a fixed **24,000 environment-step** budget and evaluated deterministically over 20 episodes per seed.

### CartPole-v1 (3 seeds: 42, 7, 123 · Solved >= 475)

| Algorithm | Mean Final Return | Std Across Seeds | Best Seed | Solve Rate | Mean Steps to Solve |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ppo` (GAE)** | **500.0** | **0.0** | 500.0 | **100%** | **8,192** |
| `dueling_double_dqn` | 268.4 | 163.8 | 500.0 | 33% | 24,000 |
| `dqn` | 190.2 | 30.4 | 231.0 | 0% | — |

Under a tight 24k-step budget, PPO solves every seed to the 500-step ceiling in 8,192 steps. Double+Dueling DQN reaches 500/500 on seed 42 and outperforms vanilla DQN on average, while off-policy Q-learning exhibits higher seed variance before full convergence.

![CartPole-v1 Multi-Seed Learning Curves](reports/figures/cartpole_learning_curves.png)

### Acrobot-v1 (2 seeds: 42, 7 · Solved >= -100)

| Algorithm | Mean Final Return | Std Across Seeds | Best Seed | Solve Rate | Mean Steps to Solve |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ppo` (GAE)** | **-79.8** | **1.4** | **-78.4** | **100%** | **8,192** |
| `dueling_double_dqn` | -85.4 | 3.3 | -82.1 | **100%** | 16,000 |

Both PPO and Double+Dueling DQN solve sparse-reward two-link swing-up control across every seed, with PPO converging in half the environment interactions.

![Acrobot-v1 Multi-Seed Learning Curves](reports/figures/acrobot_benchmark.png)

## Phase-Space Policy Analysis

Evaluating the trained PPO Actor-Critic across `(pole_angle, pole_angular_velocity)` at `x = 0, x_dot = 0` shows a clean diagonal switching boundary separating Push Left and Push Right, with the live 500-step episode trajectory stabilized right along the `P = 0.50` manifold and Critic value peaking near the recoverable band (`V(s) ~ 98` for `gamma = 0.99`):

![CartPole-v1 Phase-Space Value and Policy Landscape](reports/figures/phase_space_policy.png)

## ONNX Control-Loop Latency

Single-state (`batch = 1`) CPU inference benchmark comparing PyTorch eager execution against ONNX Runtime FP32 for the exported CartPole PPO policy (`400` timed iterations after warmup):

| Runtime | File Size (KB) | Step p50 (µs) | Step p95 (µs) | Effective Control Rate | Action Agreement | Max Logit Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | 140.6 | 129.51 | 199.29 | 7,721 Hz | 100.0% | 0.00e+00 |
| **ONNX Runtime FP32** | **138.0** | **21.37** | **32.58** | **46,795 Hz** | **100.0%** | **5.00e-07** |

ONNX Runtime delivers a **6.06×** single-step speedup (`129.5 µs -> 21.4 µs`) with exact `100.0%` action agreement and `5.00e-7` maximum logit difference.

![ONNX Policy Control-Loop Latency Benchmark](reports/figures/onnx_policy_latency.png)

## Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Four tabs cover live episode rollouts with configurable observation disturbance noise, multi-seed CartPole and Acrobot leaderboards, an interactive 2D phase-space policy/value inspector, and the ONNX latency benchmark.

![Streamlit RL Policy Lab](assets/streamlit_preview.png)

## FastAPI Service

```bash
rl-lab serve --port 8000
# OpenAPI docs at http://localhost:8000/docs
```

Endpoints:
- `GET /health`
- `GET /policy-info`
- `POST /act` (single-step inference via `pytorch` or `onnx_fp32`)
- `POST /rollout` (live episode rollout with optional seed and noise disturbance)

Example `/act` request:

```bash
curl -X POST http://localhost:8000/act \
  -H "Content-Type: application/json" \
  -d '{
    "env_id": "CartPole-v1",
    "algorithm": "ppo",
    "observation": [0.02, -0.10, 0.05, 0.20],
    "runtime": "onnx_fp32"
  }'
```

## Setup & Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
```

Run the full multi-seed benchmark, export ONNX, and regenerate figures + GIF:

```bash
OMP_NUM_THREADS=1 rl-lab benchmark --seeds 42 7 123 --cartpole-steps 24000 --acrobot-steps 24000
```

Lint, tests, and Docker:

```bash
ruff check src tests app
pytest -v

docker build -t rl-policy-lab .
docker run -p 8000:8000 rl-policy-lab
```

## Project Layout

```text
rl-policy-lab/
├── .github/workflows/ci.yml
├── app/streamlit_app.py
├── assets/
│   ├── banner.png
│   ├── cartpole_rollout.gif
│   └── streamlit_preview.png
├── reports/
│   ├── benchmark_report.json
│   └── figures/
├── src/rl_policy_lab/
│   ├── api.py
│   ├── benchmark.py
│   ├── cli.py
│   ├── config.py
│   ├── dqn.py
│   ├── export_onnx.py
│   ├── networks.py
│   ├── ppo.py
│   ├── reporting.py
│   └── rollout.py
├── tests/
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## License

MIT ([LICENSE](LICENSE))
