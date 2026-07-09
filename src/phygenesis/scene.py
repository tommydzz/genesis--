from __future__ import annotations

import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import PhysicsConfig, PushAction, SimulationConfig


@dataclass
class SceneHandles:
    scene: Any
    ground: Any
    object: Any
    pusher: Any
    camera: Any | None = None


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def build_scene(
    physics: PhysicsConfig,
    action: PushAction,
    simulation: SimulationConfig,
) -> SceneHandles:
    """Build a single Genesis rigid-body pushing scene."""

    physics.validate()
    action.validate(physics)
    simulation.validate()

    import genesis as gs

    backend = gs.gpu if simulation.backend == "gpu" else gs.cpu
    gs.init(
        backend=backend,
        seed=simulation.seed,
        precision="32",
        logging_level="warning",
    )

    # Genesis 1.2's threaded interactive viewer can crash inside its
    # Numba/OpenGL path on Windows. There we use a Genesis rasterizer camera
    # displayed by OpenCV, while keeping the same GPU physics simulation.
    use_native_viewer = simulation.viewer and sys.platform != "win32"

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=simulation.dt,
            substeps=simulation.substeps,
            gravity=(0.0, 0.0, -9.81),
        ),
        rigid_options=gs.options.RigidOptions(
            enable_collision=True,
            enable_self_collision=False,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.75, -0.75, 0.62),
            camera_lookat=(0.12, 0.0, 0.02),
            camera_fov=42,
        ),
        vis_options=gs.options.VisOptions(
            show_world_frame=True,
            # Genesis 1.2 allocates an 8192x8192 depth texture for shadows.
            # On some Windows OpenGL contexts this produces GL_INVALID_OPERATION
            # during viewer startup even though CUDA simulation works normally.
            shadow=False,
        ),
        show_viewer=use_native_viewer,
    )

    ground = scene.add_entity(
        morph=gs.morphs.Plane(),
        material=gs.materials.Rigid(friction=physics.ground_friction),
        surface=gs.surfaces.Default(color=(0.72, 0.72, 0.75, 1.0)),
    )

    object_z = 0.5 * physics.object_size[2]
    pushed_object = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, object_z),
            size=physics.object_size,
        ),
        material=gs.materials.Rigid(
            rho=physics.object_density,
            friction=physics.object_friction,
        ),
        surface=gs.surfaces.Default(color=(0.18, 0.48, 0.90, 1.0)),
    )

    pusher_xy = action.initial_pusher_xy(physics)
    pusher = scene.add_entity(
        morph=gs.morphs.Cylinder(
            pos=(
                float(pusher_xy[0]),
                float(pusher_xy[1]),
                0.5 * physics.pusher_height,
            ),
            radius=physics.pusher_radius,
            height=physics.pusher_height,
        ),
        material=gs.materials.Rigid(
            rho=physics.pusher_density,
            friction=physics.pusher_friction,
            gravity_compensation=1.0,
        ),
        surface=gs.surfaces.Default(color=(0.92, 0.22, 0.16, 1.0)),
    )

    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(simulation.goal_xy[0], simulation.goal_xy[1], 0.001),
            size=(physics.object_size[0], physics.object_size[1], 0.002),
            fixed=True,
            collision=False,
        ),
        surface=gs.surfaces.Default(color=(0.20, 0.82, 0.34, 0.35)),
    )

    camera = None
    if simulation.viewer and sys.platform == "win32":
        camera = scene.add_camera(
            res=(960, 640),
            pos=(0.75, -0.75, 0.62),
            lookat=(0.12, 0.0, 0.02),
            fov=42,
            GUI=True,
        )

    scene.build()

    # A free primitive has six DoFs: xyz translation followed by xyz rotation.
    pusher.set_dofs_kv(
        np.array([250.0, 250.0, 250.0, 20.0, 20.0, 20.0], dtype=np.float32)
    )
    pusher.set_dofs_force_range(
        lower=np.array([-500.0] * 6, dtype=np.float32),
        upper=np.array([500.0] * 6, dtype=np.float32),
    )

    return SceneHandles(
        scene=scene,
        ground=ground,
        object=pushed_object,
        pusher=pusher,
        camera=camera,
    )


def run_rollout_on_scene(
    handles: SceneHandles,
    physics: PhysicsConfig,
    action: PushAction,
    simulation: SimulationConfig,
    *,
    reset: bool = True,
) -> list[dict[str, float | str]]:
    """Execute one push on an existing scene and return its trajectory."""

    physics.validate()
    action.validate(physics)
    simulation.validate()

    if reset:
        handles.scene.reset()

    handles.ground.set_friction(physics.ground_friction)
    handles.object.set_friction(physics.object_friction)
    handles.object.set_mass(physics.object_mass)
    handles.pusher.set_friction(physics.pusher_friction)

    pusher_xy = action.initial_pusher_xy(physics)
    handles.pusher.set_pos(
        np.array(
            [
                float(pusher_xy[0]),
                float(pusher_xy[1]),
                0.5 * physics.pusher_height,
            ],
            dtype=np.float32,
        )
    )

    direction = action.direction
    push_velocity = np.array(
        [
            action.speed * direction[0],
            action.speed * direction[1],
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )
    zero_velocity = np.zeros(6, dtype=np.float32)

    warmup_steps = round(simulation.warmup_seconds / simulation.dt)
    push_steps = round(action.duration / simulation.dt)
    settle_steps = round(simulation.settle_seconds / simulation.dt)

    records: list[dict[str, float | str]] = []
    step_index = 0
    render_interval = max(1, round(1.0 / (30.0 * simulation.dt)))

    def record(phase: str) -> None:
        object_pos = _as_numpy(handles.object.get_pos()).reshape(-1, 3)[0]
        object_quat = _as_numpy(handles.object.get_quat()).reshape(-1, 4)[0]
        pusher_pos = _as_numpy(handles.pusher.get_pos()).reshape(-1, 3)[0]
        records.append(
            {
                "step": float(step_index),
                "time": step_index * simulation.dt,
                "phase": phase,
                "object_x": float(object_pos[0]),
                "object_y": float(object_pos[1]),
                "object_z": float(object_pos[2]),
                "object_qw": float(object_quat[0]),
                "object_qx": float(object_quat[1]),
                "object_qy": float(object_quat[2]),
                "object_qz": float(object_quat[3]),
                "pusher_x": float(pusher_pos[0]),
                "pusher_y": float(pusher_pos[1]),
                "pusher_z": float(pusher_pos[2]),
            }
        )

    for phase, count, velocity in (
        ("warmup", warmup_steps, zero_velocity),
        ("push", push_steps, push_velocity),
        ("settle", settle_steps, zero_velocity),
    ):
        for _ in range(count):
            started_at = time.perf_counter()
            handles.pusher.control_dofs_velocity(velocity)
            handles.scene.step()
            step_index += 1
            record(phase)
            if handles.camera is not None and step_index % render_interval == 0:
                handles.camera.render(rgb=True)
            if simulation.realtime:
                remaining = simulation.dt - (time.perf_counter() - started_at)
                if remaining > 0:
                    time.sleep(remaining)

    if handles.camera is not None:
        handles.camera.render(rgb=True)
        if simulation.hold_viewer:
            import cv2

            print("Preview is open. Press any key in the preview window to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    return records


def run_rollout(
    physics: PhysicsConfig,
    action: PushAction,
    simulation: SimulationConfig,
) -> list[dict[str, float | str]]:
    """Build a scene, execute one push, and return its trajectory."""

    handles = build_scene(physics, action, simulation)
    return run_rollout_on_scene(
        handles,
        physics,
        action,
        simulation,
        reset=False,
    )


def save_trajectory(
    records: list[dict[str, float | str]],
    output_path: str | Path,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("Cannot save an empty trajectory.")
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    return output.resolve()
