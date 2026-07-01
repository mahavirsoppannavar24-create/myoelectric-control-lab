import unittest

import numpy as np

from myoelectric_control_lab.data.schema import Recording
from myoelectric_control_lab.signal.windowing import window_recordings


class WindowingTests(unittest.TestCase):
    def test_windows_do_not_cross_recording_boundaries(self):
        rec1 = Recording(
            emg=np.ones((10, 2)),
            sampling_rate_hz=10,
            subject_id="S1",
            session_id="D1",
            trial_id="T1",
            gesture_id=0,
            gesture_name="open",
            channel_names=("a", "b"),
            source="test",
        )
        rec2 = Recording(
            emg=np.ones((10, 2)) * 2,
            sampling_rate_hz=10,
            subject_id="S2",
            session_id="D1",
            trial_id="T2",
            gesture_id=1,
            gesture_name="close",
            channel_names=("a", "b"),
            source="test",
        )
        dataset = window_recordings([rec1, rec2], window_ms=500, stride_ms=500)
        self.assertEqual(dataset.X.shape, (4, 5, 2))
        self.assertEqual([row["trial_id"] for row in dataset.metadata], ["T1", "T1", "T2", "T2"])
        self.assertTrue(np.all(dataset.X[:2] == 1))
        self.assertTrue(np.all(dataset.X[2:] == 2))


if __name__ == "__main__":
    unittest.main()

