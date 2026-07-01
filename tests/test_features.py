import unittest

import numpy as np

from myoelectric_control_lab.signal.features import EMGFeatureExtractor


class FeatureTests(unittest.TestCase):
    def test_feature_shape_and_finite_values(self):
        X = np.zeros((3, 40, 2))
        X[:, 1::2, :] = 1.0
        features = EMGFeatureExtractor(sampling_rate_hz=200).fit_transform(X)
        self.assertEqual(features.shape, (3, 20))
        self.assertTrue(np.all(np.isfinite(features)))
        self.assertTrue(np.all(features[:, 6:8] > 0))


if __name__ == "__main__":
    unittest.main()

