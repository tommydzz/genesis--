from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np


@dataclass(frozen=True)
class PhysicsConfig:
    """Physical properties that can later become system-identification variables."""

    object_mass: float = 0.5
    object_friction: float = 0.45
    # Genesis combines a contact pair using max(friction_a, friction_b).
    # Keep the plane low so object_friction is the identifiable coefficient.
    ground_friction: float = 0.01
    pusher_friction: float = 0.15
    pusher_mass: float = 5.0
    object_size: tuple[float, float, float] = (0.16, 0.12, 0.06)
    pusher_radius: float = 0.025
    pusher_height: float = 0.08

    def validate(self) -> None:
        if self.object_mass <= 0 or self.pusher_mass <= 0:
            raise ValueError("Mass must be positive.")
        if min(self.object_size) <= 0:
            raise ValueError("Object dimensions must be positive.")
        if self.pusher_radius <= 0 or self.pusher_height <= 0:
            raise ValueError("Pusher dimensions must be positive.")
        for name, value in (
            ("object_friction", self.object_friction),
            ("ground_friction", self.ground_friction),
            ("pusher_friction", self.pusher_friction),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")

    @property
    def object_density(self) -> float:
        return self.object_mass / float(np.prod(self.object_size))

    @property
    def pusher_density(self) -> float:
        volume = pi * self.pusher_radius**2 * self.pusher_height
        return self.pusher_mass / volume


@dataclass(frozen=True)
class PushAction:
    """A single straight-line pushing action in the table plane."""

    contact_offset: float = 0.0
    direction_deg: float = 0.0
    distance: float = 0.30
    duration: float = 0.75
    prepush_gap: float = 0.01

    def validate(self, physics: PhysicsConfig) -> None:
        if self.distance < 0:
            raise ValueError("Push distance must be non-negative.")
        if self.duration <= 0:
            raise ValueError("Push duration must be positive.")
        if self.prepush_gap < 0:
            raise ValueError("Pre-push gap must be non-negative.")
        max_offset = 0.45 * max(physics.object_size[:2])
        if abs(self.contact_offset) > max_offset:
            raise ValueError(
                f"|contact_offset| must not exceed {max_offset:.4f} m for this object."
            )

    @property
    def direction(self) -> np.ndarray:
        angle = self.direction_deg * pi / 180.0
        return np.array([cos(angle), sin(angle)], dtype=np.float32)

    @property
    def tangent(self) -> np.ndarray:
        direction = self.direction
        return np.array([-direction[1], direction[0]], dtype=np.float32)

    @property
    def speed(self) -> float:
        return self.distance / self.duration

    def initial_pusher_xy(self, physics: PhysicsConfig) -> np.ndarray:
        direction = self.direction
        half_x, half_y = 0.5 * np.asarray(physics.object_size[:2])
        support = half_x * abs(direction[0]) + half_y * abs(direction[1])
        radial_distance = support + physics.pusher_radius + self.prepush_gap
        return -direction * radial_distance + self.tangent * self.contact_offset


@dataclass(frozen=True)
class SimulationConfig:
    dt: float = 0.005
    substeps: int = 2
    warmup_seconds: float = 0.35
    settle_seconds: float = 1.0
    backend: str = "gpu"
    viewer: bool = False
    realtime: bool = False
    hold_viewer: bool = True
    seed: int = 0
    goal_xy: tuple[float, float] = (0.32, 0.0)

    def validate(self) -> None:
        if self.dt <= 0:
            raise ValueError("dt must be positive.")
        if self.substeps < 1:
            raise ValueError("substeps must be at least one.")
        if self.warmup_seconds < 0 or self.settle_seconds < 0:
            raise ValueError("Warmup and settle durations must be non-negative.")
        if self.backend not in {"cpu", "gpu"}:
            raise ValueError("backend must be either 'cpu' or 'gpu'.")
