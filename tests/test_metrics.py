import unittest

import numpy as np

from myoelectric_control_lab.evaluation.abstention import abstention_curve
from myoelectric_control_lab.evaluation.metrics import (
    expected_calibration_error,
    multiclass_brier_score,
)


class MetricTests(unittest.TestCase):
    def test_brier_score_perfect_probabilities(self):
        y = np.array([0, 1, 2])
        proba = np.eye(3)
        self.assertEqual(multiclass_brier_score(y, proba, 3), 0.0)

    def test_ece_is_low_for_perfect_confident_predictions(self):
        y = np.array([0, 1, 2])
        proba = np.eye(3)
        self.assertEqual(expected_calibration_error(y, proba), 0.0)

    def test_abstention_coverage_decreases(self):
        y = np.array([0, 1, 1])
        proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
        rows = abstention_curve(y, proba, [0.5, 0.85])
        self.assertGreater(rows[0]["coverage"], rows[1]["coverage"])


if __name__ == "__main__":
    unittest.main()

