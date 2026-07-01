import unittest

import numpy as np

from myoelectric_control_lab.signal.perturbations import (
    add_sensor_noise,
    add_sensor_noise_snr,
    apply_channel_gain,
    drop_channels,
)


class PerturbationTests(unittest.TestCase):
    def test_drop_channels_only_changes_requested_channel(self):
        X = np.ones((2, 5, 3))
        out = drop_channels(X, [1])
        self.assertTrue(np.all(out[:, :, 1] == 0))
        self.assertTrue(np.all(out[:, :, 0] == 1))
        self.assertTrue(np.all(out[:, :, 2] == 1))

    def test_channel_gain(self):
        X = np.ones((1, 2, 2))
        out = apply_channel_gain(X, {1: 2.5})
        self.assertTrue(np.all(out[:, :, 0] == 1))
        self.assertTrue(np.all(out[:, :, 1] == 2.5))

    def test_noise_is_deterministic_with_seed(self):
        X = np.ones((2, 5, 3))
        a = add_sensor_noise(X, 0.1, random_seed=9)
        b = add_sensor_noise(X, 0.1, random_seed=9)
        self.assertTrue(np.allclose(a, b))

    def test_snr_noise_uses_channel_power(self):
        rng = np.random.default_rng(2)
        X = rng.normal(0, 1, size=(30, 40, 2))
        out = add_sensor_noise_snr(X, snr_db=20.0, random_seed=5)
        noise = out - X
        signal_power = np.mean(X**2, axis=(0, 1))
        noise_power = np.mean(noise**2, axis=(0, 1))
        measured_snr = 10 * np.log10(signal_power / noise_power)
        self.assertTrue(np.all(np.abs(measured_snr - 20.0) < 1.5))


if __name__ == "__main__":
    unittest.main()
