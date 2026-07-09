from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class CEMConfig:
    population: int = 12
    elite_count: int = 4
    iterations: int = 3
    smoothing: float = 0.25
    min_std_fraction: float = 0.015
    seed: int = 0

    def validate(self) -> None:
        if self.population < 2:
            raise ValueError("population must be at least two.")
        if not 1 <= self.elite_count < self.population:
            raise ValueError("elite_count must be in [1, population).")
        if self.iterations < 1:
            raise ValueError("iterations must be positive.")
        if not 0.0 <= self.smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1).")


@dataclass
class CEMResult:
    parameters: np.ndarray
    loss: float
    history: list[dict[str, float | int]]


def minimize_cem(
    objective: Callable[[np.ndarray], float],
    bounds: np.ndarray,
    initial_mean: np.ndarray,
    config: CEMConfig,
    *,
    label: str = "CEM",
) -> CEMResult:
    """Minimize a black-box objective with a clipped Gaussian CEM."""

    config.validate()
    bounds = np.asarray(bounds, dtype=np.float64)
    mean = np.asarray(initial_mean, dtype=np.float64).copy()
    if bounds.shape != (len(mean), 2):
        raise ValueError("bounds must have shape (n_parameters, 2).")

    lower, upper = bounds[:, 0], bounds[:, 1]
    span = upper - lower
    if np.any(span <= 0):
        raise ValueError("Each upper bound must exceed its lower bound.")
    mean = np.clip(mean, lower, upper)
    std = 0.25 * span
    min_std = config.min_std_fraction * span
    rng = np.random.default_rng(config.seed)

    best_parameters = mean.copy()
    best_loss = float(objective(best_parameters))
    evaluations = 1
    history: list[dict[str, float | int]] = []

    for iteration in range(config.iterations):
        samples = rng.normal(mean, std, size=(config.population, len(mean)))
        samples = np.clip(samples, lower, upper)
        losses = np.array([objective(sample) for sample in samples], dtype=np.float64)
        evaluations += len(samples)

        elite_indices = np.argsort(losses)[: config.elite_count]
        elites = samples[elite_indices]
        elite_mean = elites.mean(axis=0)
        elite_std = elites.std(axis=0)
        mean = config.smoothing * mean + (1.0 - config.smoothing) * elite_mean
        std = np.maximum(
            config.smoothing * std + (1.0 - config.smoothing) * elite_std,
            min_std,
        )

        iteration_best_index = int(np.argmin(losses))
        iteration_best_loss = float(losses[iteration_best_index])
        if iteration_best_loss < best_loss:
            best_loss = iteration_best_loss
            best_parameters = samples[iteration_best_index].copy()

        row: dict[str, float | int] = {
            "iteration": iteration,
            "evaluations": evaluations,
            "iteration_best_loss": iteration_best_loss,
            "global_best_loss": best_loss,
            "elite_mean_loss": float(losses[elite_indices].mean()),
        }
        history.append(row)
        print(
            f"[{label}] iteration {iteration + 1}/{config.iterations}: "
            f"best={best_loss:.6f}, elite_mean={row['elite_mean_loss']:.6f}"
        )

    final_loss = float(objective(best_parameters))
    if final_loss < best_loss:
        best_loss = final_loss
    return CEMResult(
        parameters=best_parameters,
        loss=best_loss,
        history=history,
    )

