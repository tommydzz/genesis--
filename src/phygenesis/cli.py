from __future__ import annotations

import argparse
import sys

from .config import PhysicsConfig, PushAction, SimulationConfig
from .scene import run_rollout, save_trajectory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the parameterized PhyGenesis planar pushing scene."
    )
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--fast-viewer",
        action="store_true",
        help="Do not pace viewer playback to simulation time.",
    )
    parser.add_argument(
        "--no-hold",
        action="store_true",
        help="Close immediately after rollout instead of holding the viewer open.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--warmup", type=float, default=0.35)
    parser.add_argument("--settle", type=float, default=1.0)

    parser.add_argument("--mass", type=float, default=0.5)
    parser.add_argument("--object-friction", type=float, default=0.45)
    parser.add_argument("--ground-friction", type=float, default=0.55)
    parser.add_argument("--pusher-friction", type=float, default=0.15)

    parser.add_argument("--contact-offset", type=float, default=0.0)
    parser.add_argument("--direction-deg", type=float, default=0.0)
    parser.add_argument("--distance", type=float, default=0.30)
    parser.add_argument("--duration", type=float, default=0.75)
    parser.add_argument("--prepush-gap", type=float, default=0.01)

    parser.add_argument("--goal-x", type=float, default=0.32)
    parser.add_argument("--goal-y", type=float, default=0.0)
    parser.add_argument("--output", default="outputs/trajectory.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    physics = PhysicsConfig(
        object_mass=args.mass,
        object_friction=args.object_friction,
        ground_friction=args.ground_friction,
        pusher_friction=args.pusher_friction,
    )
    action = PushAction(
        contact_offset=args.contact_offset,
        direction_deg=args.direction_deg,
        distance=args.distance,
        duration=args.duration,
        prepush_gap=args.prepush_gap,
    )
    simulation = SimulationConfig(
        dt=args.dt,
        substeps=args.substeps,
        warmup_seconds=args.warmup,
        settle_seconds=args.settle,
        backend=args.backend,
        viewer=args.viewer,
        realtime=args.viewer and not args.fast_viewer,
        hold_viewer=not args.no_hold,
        seed=args.seed,
        goal_xy=(args.goal_x, args.goal_y),
    )

    records = run_rollout(physics, action, simulation)
    output = save_trajectory(records, args.output)
    final = records[-1]
    print(f"Trajectory saved to: {output}")
    print(
        "Final object pose: "
        f"x={final['object_x']:.4f}, y={final['object_y']:.4f}, "
        f"z={final['object_z']:.4f}"
    )
    if args.viewer and not args.no_hold and sys.platform != "win32":
        try:
            input("Viewer is open. Press Enter to close...")
        except (EOFError, KeyboardInterrupt):
            pass


if __name__ == "__main__":
    main()
