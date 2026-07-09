from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from math import atan2, degrees, hypot
from pathlib import Path
from typing import Callable

import numpy as np

from .cem import CEMConfig, CEMResult, minimize_cem
from .config import PhysicsConfig, PushAction, SimulationConfig
from .metrics import trajectory_metrics
from .reporting import save_experiment_report, save_trajectory_svg
from .scene import build_scene, run_rollout_on_scene, save_trajectory


@dataclass(frozen=True)
class ExperimentConfig:
    output_dir: str = "outputs/experiment"
    success_threshold: float = 0.05
    target_physics: PhysicsConfig = PhysicsConfig(
        object_mass=0.72,
        object_friction=0.28,
    )
    target_action: PushAction = PushAction(
        contact_offset=0.025,
        direction_deg=12.0,
        distance=0.34,
        duration=0.60,
    )
    nominal_physics: PhysicsConfig = PhysicsConfig(
        object_mass=0.50,
        object_friction=0.45,
    )
    simulation: SimulationConfig = SimulationConfig(
        dt=0.01,
        substeps=2,
        warmup_seconds=0.20,
        settle_seconds=0.60,
        backend="gpu",
        viewer=False,
        seed=0,
    )
    cem: CEMConfig = CEMConfig()
    joint_cem: CEMConfig = CEMConfig(
        population=32,
        elite_count=8,
        iterations=6,
        smoothing=0.15,
        seed=11,
    )


def _action_from_vector(values: np.ndarray, duration: float) -> PushAction:
    return PushAction(
        contact_offset=float(values[0]),
        direction_deg=float(values[1]),
        distance=float(values[2]),
        duration=duration,
    )


def _joint_from_vector(
    values: np.ndarray,
    template: PhysicsConfig,
    duration: float,
) -> tuple[PhysicsConfig, PushAction]:
    physics = PhysicsConfig(
        object_mass=float(values[0]),
        object_friction=float(values[1]),
        ground_friction=template.ground_friction,
        pusher_friction=template.pusher_friction,
        pusher_mass=template.pusher_mass,
        object_size=template.object_size,
        pusher_radius=template.pusher_radius,
        pusher_height=template.pusher_height,
    )
    action = _action_from_vector(values[2:], duration)
    return physics, action


def _save_history(path: Path, result: CEMResult) -> None:
    if not result.history:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result.history[0].keys()))
        writer.writeheader()
        writer.writerows(result.history)


def run_experiment(config: ExperimentConfig) -> dict[str, object]:
    """Run A/B/C comparison using one reusable Genesis scene."""

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    handles = build_scene(
        config.nominal_physics,
        config.target_action,
        config.simulation,
    )
    target_records = run_rollout_on_scene(
        handles,
        config.target_physics,
        config.target_action,
        config.simulation,
    )
    save_trajectory(target_records, output_dir / "target.csv")

    target_final = target_records[-1]
    target_x = float(target_final["object_x"])
    target_y = float(target_final["object_y"])
    direct_angle = degrees(atan2(target_y, target_x))
    direct_distance = hypot(target_x, target_y) + 0.04
    baseline_action = PushAction(
        contact_offset=0.0,
        direction_deg=direct_angle,
        distance=float(np.clip(direct_distance, 0.15, 0.45)),
        duration=config.target_action.duration,
    )
    baseline_records = run_rollout_on_scene(
        handles,
        config.nominal_physics,
        baseline_action,
        config.simulation,
    )
    save_trajectory(baseline_records, output_dir / "baseline_A.csv")
    baseline_metrics = trajectory_metrics(
        baseline_records,
        target_records,
        success_threshold=config.success_threshold,
    )

    def score(
        physics: PhysicsConfig,
        action: PushAction,
    ) -> tuple[float, list[dict[str, float | str]]]:
        records = run_rollout_on_scene(
            handles,
            physics,
            action,
            config.simulation,
        )
        metrics = trajectory_metrics(
            records,
            target_records,
            success_threshold=config.success_threshold,
        )
        loss = float(metrics["objective"])
        if not np.isfinite(loss):
            return 1e6, records
        return loss, records

    action_bounds = np.array(
        [
            [-0.05, 0.05],
            [-30.0, 30.0],
            [0.15, 0.45],
        ],
        dtype=np.float64,
    )
    action_initial = np.array(
        [
            baseline_action.contact_offset,
            baseline_action.direction_deg,
            baseline_action.distance,
        ],
        dtype=np.float64,
    )

    def action_objective(values: np.ndarray) -> float:
        action = _action_from_vector(values, config.target_action.duration)
        loss, _ = score(config.nominal_physics, action)
        return loss

    action_result = minimize_cem(
        action_objective,
        action_bounds,
        action_initial,
        config.cem,
        label="B action-only",
    )
    best_action = _action_from_vector(
        action_result.parameters,
        config.target_action.duration,
    )
    _, action_records = score(config.nominal_physics, best_action)
    action_metrics = trajectory_metrics(
        action_records,
        target_records,
        success_threshold=config.success_threshold,
    )
    save_trajectory(action_records, output_dir / "cem_B_action.csv")
    _save_history(output_dir / "cem_B_history.csv", action_result)

    joint_bounds = np.vstack(
        (
            np.array([[0.20, 1.00], [0.10, 0.90]], dtype=np.float64),
            action_bounds,
        )
    )
    joint_initial = np.concatenate(
        (
            np.array(
                [
                    config.nominal_physics.object_mass,
                    config.nominal_physics.object_friction,
                ]
            ),
            action_result.parameters,
        )
    )

    def joint_objective(values: np.ndarray) -> float:
        physics, action = _joint_from_vector(
            values,
            config.nominal_physics,
            config.target_action.duration,
        )
        loss, _ = score(physics, action)
        return loss

    joint_result = minimize_cem(
        joint_objective,
        joint_bounds,
        joint_initial,
        config.joint_cem,
        label="C action+physics",
    )
    best_physics, best_joint_action = _joint_from_vector(
        joint_result.parameters,
        config.nominal_physics,
        config.target_action.duration,
    )
    _, joint_records = score(best_physics, best_joint_action)
    joint_metrics = trajectory_metrics(
        joint_records,
        target_records,
        success_threshold=config.success_threshold,
    )
    save_trajectory(joint_records, output_dir / "cem_C_joint.csv")
    _save_history(output_dir / "cem_C_history.csv", joint_result)

    summary: dict[str, object] = {
        "target": {
            "physics": asdict(config.target_physics),
            "action": asdict(config.target_action),
            "final_xy": [target_x, target_y],
        },
        "A_direction_only": {
            "physics": asdict(config.nominal_physics),
            "action": asdict(baseline_action),
            "metrics": baseline_metrics,
        },
        "B_action_only": {
            "physics": asdict(config.nominal_physics),
            "action": asdict(best_action),
            "metrics": action_metrics,
        },
        "C_action_and_physics": {
            "physics": asdict(best_physics),
            "action": asdict(best_joint_action),
            "metrics": joint_metrics,
        },
        "action_cem": asdict(config.cem),
        "joint_cem": asdict(config.joint_cem),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_trajectory_svg(
        {
            "Target": target_records,
            "A direction only": baseline_records,
            "B action only": action_records,
            "C action + physics": joint_records,
        },
        output_dir / "trajectory_comparison.svg",
    )
    save_experiment_report(summary, output_dir / "report.md")
    return summary
