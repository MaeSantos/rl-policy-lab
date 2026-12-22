"""ONNX FP32 export, numerical parity verification, and real-time control-loop latency benchmarking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from rl_policy_lab.networks import PolicyExportWrapper


def export_policy_to_onnx(
    algorithm: str,
    model: nn.Module,
    obs_dim: int,
    output_path: Path,
) -> Path:
    """Export an RL policy network to ONNX FP32 returning (action_scores, state_value)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = PolicyExportWrapper(algorithm, model.eval().cpu()).eval()
    dummy = torch.randn(1, obs_dim, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action_scores", "state_value"],
        dynamic_axes={
            "obs": {0: "batch"},
            "action_scores": {0: "batch"},
            "state_value": {0: "batch"},
        },
        dynamo=False,
    )
    return output_path


def create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _time_loop(fn: Any, warmup: int = 40, runs: int = 400) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    times_us: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_us.append((time.perf_counter() - t0) * 1_000_000.0)
    arr = np.asarray(times_us, dtype=float)
    return round(float(np.percentile(arr, 50)), 2), round(float(np.percentile(arr, 95)), 2)


def benchmark_policy_runtimes(
    algorithm: str,
    model: nn.Module,
    obs_dim: int,
    ckpt_path: Path,
    onnx_path: Path,
    runs: int = 400,
) -> dict[str, Any]:
    """Compare PyTorch FP32 vs ONNX Runtime FP32 for single-step control latency and parity."""
    wrapper = PolicyExportWrapper(algorithm, model.eval().cpu()).eval()
    ort_sess = create_ort_session(onnx_path)

    rng = np.random.default_rng(42)
    test_obs = rng.normal(0.0, 0.5, size=(128, obs_dim)).astype(np.float32)

    with torch.no_grad():
        pt_scores, pt_vals = wrapper(torch.from_numpy(test_obs))
    ort_scores, ort_vals = ort_sess.run(["action_scores", "state_value"], {"obs": test_obs})

    max_score_diff = float(np.max(np.abs(pt_scores.numpy() - ort_scores)))
    max_val_diff = float(np.max(np.abs(pt_vals.numpy() - ort_vals)))
    action_agreement = float(
        (np.argmax(pt_scores.numpy(), axis=1) == np.argmax(ort_scores, axis=1)).mean()
    )

    x1_np = test_obs[:1]
    x1_pt = torch.from_numpy(x1_np)

    def _pt_step() -> None:
        with torch.no_grad():
            wrapper(x1_pt)

    pt_p50_us, pt_p95_us = _time_loop(_pt_step, runs=runs)
    ort_p50_us, ort_p95_us = _time_loop(
        lambda: ort_sess.run(["action_scores", "state_value"], {"obs": x1_np}),
        runs=runs,
    )

    pt_hz = round(1_000_000.0 / max(pt_p50_us, 1e-3), 0)
    ort_hz = round(1_000_000.0 / max(ort_p50_us, 1e-3), 0)

    return {
        "algorithm": algorithm,
        "obs_dim": obs_dim,
        "action_agreement": round(action_agreement, 4),
        "max_score_diff": round(max_score_diff, 7),
        "max_value_diff": round(max_val_diff, 7),
        "speedup_vs_pytorch": round(pt_p50_us / max(ort_p50_us, 1e-3), 2),
        "runtimes": [
            {
                "runtime": "PyTorch FP32",
                "file_size_kb": round(ckpt_path.stat().st_size / 1024.0, 1),
                "step_p50_us": pt_p50_us,
                "step_p95_us": pt_p95_us,
                "control_freq_hz": int(pt_hz),
            },
            {
                "runtime": "ONNX Runtime FP32",
                "file_size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
                "step_p50_us": ort_p50_us,
                "step_p95_us": ort_p95_us,
                "control_freq_hz": int(ort_hz),
            },
        ],
    }
