"""Command-line interface for running RL benchmarks and serving trained policies."""

from __future__ import annotations

import argparse
from pathlib import Path

from rl_policy_lab.benchmark import run_full_benchmark
from rl_policy_lab.config import ARTIFACTS_DIR, ASSETS_DIR, REPORTS_DIR


def _cmd_benchmark(args: argparse.Namespace) -> None:
    report = run_full_benchmark(
        seeds=tuple(args.seeds),
        cartpole_steps=args.cartpole_steps,
        acrobot_steps=args.acrobot_steps,
        artifact_dir=Path(args.artifact_dir),
        reports_dir=Path(args.reports_dir),
        figures_dir=Path(args.reports_dir) / "figures",
        assets_dir=Path(args.assets_dir),
        generate_plots=not args.no_plots,
        generate_gif=not args.no_gif,
    )

    print(f"\nCartPole Champion: {report['cartpole_champion']}")
    for env_id, env_rep in report["environments"].items():
        print(f"\n{env_id} Leaderboard (solved >= {env_rep['solved_threshold']}):")
        for row in env_rep["summary"]:
            print(
                f"  - {row['algorithm']:<20} mean={row['mean_final_return']:>6.1f} +/- {row['std_final_return']:<5.1f} | "
                f"solve_rate={row['solve_rate']:.0%} | steps_to_solve={row['mean_steps_to_solve']}"
            )
    ob = report["onnx_benchmark"]
    print(
        f"\nONNX Policy Benchmark ({ob['algorithm']}): "
        f"speedup={ob['speedup_vs_pytorch']:.2f}x | agreement={ob['action_agreement']:.1%} | "
        f"max_diff={ob['max_score_diff']:.2e}"
    )


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("rl_policy_lab.api:app", host=args.host, port=args.port, reload=args.reload)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rl-lab",
        description="PyTorch Deep RL Benchmark & Policy Inspector CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Train multi-seed DQN, Double+Dueling DQN, and PPO.")
    p_bench.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    p_bench.add_argument("--cartpole-steps", type=int, default=45_000)
    p_bench.add_argument("--acrobot-steps", type=int, default=40_000)
    p_bench.add_argument("--artifact-dir", type=str, default=str(ARTIFACTS_DIR))
    p_bench.add_argument("--reports-dir", type=str, default=str(REPORTS_DIR))
    p_bench.add_argument("--assets-dir", type=str, default=str(ASSETS_DIR))
    p_bench.add_argument("--no-plots", action="store_true")
    p_bench.add_argument("--no-gif", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_serve = sub.add_parser("serve", help="Start FastAPI policy server.")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
