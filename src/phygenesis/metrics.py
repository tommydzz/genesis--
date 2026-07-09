from __future__ import annotations

from typing import Any

import numpy as np


def _yaw_from_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion.T
    return np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def records_to_planar(records: list[dict[str, Any]]) -> np.ndarray:
    """Convert rollout records to columns [x, y, yaw]."""

    if not records:
        raise ValueError("Trajectory records cannot be empty.")
    position = np.array(
        [[row["object_x"], row["object_y"]] for row in records],
        dtype=np.float64,
    )
    quaternion = np.array(
        [
            [
                row["object_qw"],
                row["object_qx"],
                row["object_qy"],
                row["object_qz"],
            ]
            for row in records
        ],
        dtype=np.float64,
    )
    yaw = _yaw_from_wxyz(quaternion)
    return np.column_stack((position, yaw))


def _resample(trajectory: np.ndarray, length: int) -> np.ndarray:
    if len(trajectory) == length:
        return trajectory
    old_t = np.linspace(0.0, 1.0, len(trajectory))
    new_t = np.linspace(0.0, 1.0, length)
    unwrapped_yaw = np.unwrap(trajectory[:, 2])
    return np.column_stack(
        (
            np.interp(new_t, old_t, trajectory[:, 0]),
            np.interp(new_t, old_t, trajectory[:, 1]),
            np.interp(new_t, old_t, unwrapped_yaw),
        )
    )


def trajectory_metrics(
    candidate_records: list[dict[str, Any]],
    target_records: list[dict[str, Any]],
    *,
    success_threshold: float = 0.05,
) -> dict[str, float | bool]:
    target = records_to_planar(target_records)
    candidate = _resample(records_to_planar(candidate_records), len(target))

    position_delta = candidate[:, :2] - target[:, :2]
    position_error = np.linalg.norm(position_delta, axis=1)
    yaw_delta = np.arctan2(
        np.sin(candidate[:, 2] - target[:, 2]),
        np.cos(candidate[:, 2] - target[:, 2]),
    )

    trajectory_rmse = float(np.sqrt(np.mean(position_error**2)))
    final_position_error = float(position_error[-1])
    orientation_rmse = float(np.sqrt(np.mean(yaw_delta**2)))
    objective = (
        trajectory_rmse
        + 2.0 * final_position_error
        + 0.05 * orientation_rmse
    )
    return {
        "objective": objective,
        "success": final_position_error <= success_threshold,
        "final_position_error": final_position_error,
        "trajectory_rmse": trajectory_rmse,
        "orientation_rmse_rad": orientation_rmse,
    }

