from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import records_to_planar


def save_trajectory_svg(
    trajectories: dict[str, list[dict[str, Any]]],
    output_path: str | Path,
) -> Path:
    """Create a dependency-free top-down SVG comparison plot."""

    colors = {
        "Target": "#111827",
        "A direction only": "#dc2626",
        "B action only": "#2563eb",
        "C action + physics": "#16a34a",
    }
    planar = {name: records_to_planar(rows) for name, rows in trajectories.items()}
    all_xy = np.concatenate([value[:, :2] for value in planar.values()])
    minimum = all_xy.min(axis=0)
    maximum = all_xy.max(axis=0)
    span = np.maximum(maximum - minimum, 0.05)
    padding = 0.12 * span
    minimum -= padding
    maximum += padding
    span = maximum - minimum

    width, height = 900, 650
    margin_left, margin_top, margin_right, margin_bottom = 85, 55, 40, 75
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    def project(points: np.ndarray) -> np.ndarray:
        x = margin_left + (points[:, 0] - minimum[0]) / span[0] * plot_width
        y = margin_top + (maximum[1] - points[:, 1]) / span[1] * plot_height
        return np.column_stack((x, y))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="85" y="30" font-family="sans-serif" font-size="22" '
        'font-weight="600" fill="#111827">PhyGenesis trajectory comparison</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_width}" '
        f'height="{plot_height}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    for fraction in np.linspace(0.0, 1.0, 6):
        x = margin_left + fraction * plot_width
        y = margin_top + fraction * plot_height
        lines.append(
            f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" '
            f'y2="{margin_top + plot_height}" stroke="#e2e8f0"/>'
        )
        lines.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" '
            f'x2="{margin_left + plot_width}" y2="{y:.1f}" stroke="#e2e8f0"/>'
        )

    for name, trajectory in planar.items():
        points = project(trajectory[:, :2])
        point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        color = colors.get(name, "#64748b")
        dash = ' stroke-dasharray="8 6"' if name == "Target" else ""
        lines.append(
            f'<polyline points="{point_text}" fill="none" stroke="{color}" '
            f'stroke-width="3"{dash}/>'
        )
        start_x, start_y = points[0]
        end_x, end_y = points[-1]
        lines.append(
            f'<circle cx="{start_x:.2f}" cy="{start_y:.2f}" r="4" '
            f'fill="#ffffff" stroke="{color}" stroke-width="2"/>'
        )
        lines.append(
            f'<circle cx="{end_x:.2f}" cy="{end_y:.2f}" r="5" fill="{color}"/>'
        )

    legend_x, legend_y = margin_left + 15, margin_top + 20
    for index, name in enumerate(trajectories):
        y = legend_y + index * 27
        color = colors.get(name, "#64748b")
        lines.append(
            f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 32}" y2="{y}" '
            f'stroke="{color}" stroke-width="4"/>'
        )
        lines.append(
            f'<text x="{legend_x + 42}" y="{y + 5}" font-family="sans-serif" '
            f'font-size="15" fill="#111827">{escape(name)}</text>'
        )

    lines.extend(
        [
            f'<text x="{margin_left + plot_width / 2:.1f}" y="{height - 22}" '
            'text-anchor="middle" font-family="sans-serif" font-size="16">x (m)</text>',
            f'<text x="25" y="{margin_top + plot_height / 2:.1f}" '
            'text-anchor="middle" transform="rotate(-90 25 '
            f'{margin_top + plot_height / 2:.1f})" font-family="sans-serif" '
            'font-size="16">y (m)</text>',
            "</svg>",
        ]
    )

    output = Path(output_path)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output.resolve()


def save_experiment_report(
    summary: dict[str, Any],
    output_path: str | Path,
) -> Path:
    rows = []
    for key, label in (
        ("A_direction_only", "A: direction only"),
        ("B_action_only", "B: action search"),
        ("C_action_and_physics", "C: action + physics"),
    ):
        metrics = summary[key]["metrics"]
        rows.append(
            f"| {label} | {bool(metrics['success'])} | "
            f"{100.0 * metrics['final_position_error']:.3f} | "
            f"{100.0 * metrics['trajectory_rmse']:.3f} | "
            f"{metrics['orientation_rmse_rad']:.4f} |"
        )

    target_physics = summary["target"]["physics"]
    estimated_physics = summary["C_action_and_physics"]["physics"]
    report = "\n".join(
        [
            "# PhyGenesis experiment report",
            "",
            "## Metrics",
            "",
            "| Method | Success | Final error (cm) | Trajectory RMSE (cm) | Yaw RMSE (rad) |",
            "|---|---:|---:|---:|---:|",
            *rows,
            "",
            "## Hidden vs estimated physics",
            "",
            "| Parameter | Hidden target | C estimate | Absolute error |",
            "|---|---:|---:|---:|",
            f"| Mass (kg) | {target_physics['object_mass']:.4f} | "
            f"{estimated_physics['object_mass']:.4f} | "
            f"{abs(target_physics['object_mass'] - estimated_physics['object_mass']):.4f} |",
            f"| Friction | {target_physics['object_friction']:.4f} | "
            f"{estimated_physics['object_friction']:.4f} | "
            f"{abs(target_physics['object_friction'] - estimated_physics['object_friction']):.4f} |",
            "",
            "## Interpretation",
            "",
            "A low trajectory error does not by itself guarantee correct physical parameters. "
            "In this experiment, action parameters can compensate for mass or friction errors. "
            "This is evidence of practical non-identifiability under the current single-trajectory setup, "
            "not a proof of structural non-identifiability. Multi-trajectory identification is the next "
            "recommended experiment.",
            "",
            "See `trajectory_comparison.svg` for the top-down paths and `summary.json` for all parameters.",
            "",
        ]
    )
    output = Path(output_path)
    output.write_text(report, encoding="utf-8")
    return output.resolve()
