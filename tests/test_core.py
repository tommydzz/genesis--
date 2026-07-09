import unittest

import numpy as np

from phygenesis.cem import CEMConfig, minimize_cem
from phygenesis.metrics import records_to_planar, trajectory_metrics


def make_records(xs, ys):
    return [
        {
            "object_x": x,
            "object_y": y,
            "object_qw": 1.0,
            "object_qx": 0.0,
            "object_qy": 0.0,
            "object_qz": 0.0,
        }
        for x, y in zip(xs, ys)
    ]


class MetricsTests(unittest.TestCase):
    def test_identical_trajectory_has_zero_loss(self):
        records = make_records([0.0, 0.1], [0.0, 0.02])
        metrics = trajectory_metrics(records, records)
        self.assertAlmostEqual(metrics["objective"], 0.0)
        self.assertTrue(metrics["success"])

    def test_records_to_planar(self):
        trajectory = records_to_planar(make_records([0.0], [0.0]))
        np.testing.assert_allclose(trajectory, [[0.0, 0.0, 0.0]])


class CEMTests(unittest.TestCase):
    def test_cem_improves_quadratic(self):
        initial = np.array([-0.8, 0.8])
        initial_loss = float(np.sum((initial - 0.2) ** 2))
        result = minimize_cem(
            lambda values: float(np.sum((values - 0.2) ** 2)),
            np.array([[-1.0, 1.0], [-1.0, 1.0]]),
            initial,
            CEMConfig(population=20, elite_count=5, iterations=5, seed=7),
            label="test",
        )
        self.assertLess(result.loss, initial_loss)


if __name__ == "__main__":
    unittest.main()

