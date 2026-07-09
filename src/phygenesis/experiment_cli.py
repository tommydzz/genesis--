from __future__ import annotations

import argparse
import json

from .cem import CEMConfig
from .config import SimulationConfig
from .experiment import ExperimentConfig, run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a hidden target trajectory and run A/B/C pushing experiments."
    )
    parser.add_argument("--output-dir", default="outputs/experiment")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--elite-count", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--joint-population", type=int, default=32)
    parser.add_argument("--joint-elite-count", type=int, default=8)
    parser.add_argument("--joint-iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.20)
    parser.add_argument("--settle", type=float, default=0.60)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ExperimentConfig(
        output_dir=args.output_dir,
        simulation=SimulationConfig(
            dt=args.dt,
            substeps=2,
            warmup_seconds=args.warmup,
            settle_seconds=args.settle,
            backend=args.backend,
            viewer=False,
            seed=args.seed,
        ),
        cem=CEMConfig(
            population=args.population,
            elite_count=args.elite_count,
            iterations=args.iterations,
            seed=args.seed,
        ),
        joint_cem=CEMConfig(
            population=args.joint_population,
            elite_count=args.joint_elite_count,
            iterations=args.joint_iterations,
            smoothing=0.15,
            seed=args.seed + 11,
        ),
    )
    summary = run_experiment(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Experiment artifacts saved under: {args.output_dir}")


if __name__ == "__main__":
    main()
