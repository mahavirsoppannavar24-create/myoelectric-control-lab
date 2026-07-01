import unittest

import numpy as np

from myoelectric_control_lab.evaluation.splits import (
    assert_no_group_overlap,
    split_train_calibration_by_group,
    subject_group_kfold,
)


class SplitTests(unittest.TestCase):
    def test_subject_group_kfold_has_no_subject_overlap(self):
        y = np.array([0, 1] * 8)
        subjects = np.array(["S1"] * 4 + ["S2"] * 4 + ["S3"] * 4 + ["S4"] * 4)
        splits = subject_group_kfold(y, subjects, n_splits=4)
        self.assertEqual(len(splits), 4)
        for train_idx, test_idx in splits:
            assert_no_group_overlap(train_idx, test_idx, subjects)

    def test_calibration_split_is_group_disjoint_from_fit_split(self):
        train_idx = np.arange(12)
        subjects = np.array(["S1"] * 3 + ["S2"] * 3 + ["S3"] * 3 + ["S4"] * 3)
        fit_idx, calibration_idx = split_train_calibration_by_group(
            train_idx,
            subjects,
            calibration_fraction=0.5,
            random_seed=11,
        )
        assert_no_group_overlap(fit_idx, calibration_idx, subjects)
        self.assertGreater(len(fit_idx), 0)
        self.assertGreater(len(calibration_idx), 0)


if __name__ == "__main__":
    unittest.main()
