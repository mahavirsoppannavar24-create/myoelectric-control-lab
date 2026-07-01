import tempfile
import unittest
from pathlib import Path

import numpy as np

from myoelectric_control_lab.data.schema import WindowedDataset
from myoelectric_control_lab.reporting.markdown import write_report


class ReportTests(unittest.TestCase):
    def test_report_generation_labels_synthetic_results_clearly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "report.md"
            dataset = WindowedDataset(
                X=np.zeros((2, 4, 1)),
                y=np.array([0, 1]),
                labels=("open", "close"),
                metadata=[],
            )
            write_report(
                report_path=report_path,
                config={
                    "dataset": {"kind": "synthetic"},
                    "split": {"method": "subject_group_kfold"},
                    "models": ["lda"],
                    "windowing": {"window_ms": 200, "stride_ms": 100},
                    "robustness": [],
                },
                dataset=dataset,
                results={
                    "lda": {
                        "aggregate_metrics": {
                            "accuracy": 1,
                            "balanced_accuracy": 1,
                            "macro_f1": 1,
                            "multiclass_brier": 0,
                            "expected_calibration_error": 0,
                        },
                        "abstention": [
                            {
                                "threshold": 0.5,
                                "coverage": 1,
                                "abstention_rate": 0,
                                "covered_accuracy": 1,
                                "covered_macro_f1": 1,
                                "per_gesture_abstention_rate": {"open": 0, "close": 0},
                            }
                        ],
                        "robustness": {},
                        "plots": {
                            "confusion_matrix": "plots/confusion.png",
                            "calibration": "plots/calibration.png",
                            "abstention": "plots/abstention.png",
                        },
                    }
                },
                split_audit_path=Path("split_audit.csv"),
                versions={"python": "test"},
            )
            text = report_path.read_text(encoding="utf-8")
            self.assertIn("not a medical device", text)
            self.assertIn("synthetic mock EMG", text)
            self.assertIn("Synthetic Pipeline Check Results", text)
            self.assertIn("not GRABMyo baseline results", text)


if __name__ == "__main__":
    unittest.main()
