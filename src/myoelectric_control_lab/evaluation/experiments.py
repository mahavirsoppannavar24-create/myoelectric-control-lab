from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from ..config import save_config
from ..data.synthetic import generate_synthetic_recordings
from ..models.registry import build_model_pipeline
from ..reporting.markdown import write_report
from ..reporting.plots import (
    plot_abstention,
    plot_calibration,
    plot_confusion_matrix,
)
from ..reporting.versions import collect_versions
from ..signal.perturbations import (
    add_sensor_noise_snr,
    apply_channel_gain,
    drop_channels,
)
from ..signal.windowing import window_recordings
from .abstention import abstention_curve
from .metrics import calibration_bins, evaluate_classification
from .splits import (
    assert_no_group_overlap,
    split_train_calibration_by_group,
    subject_group_kfold,
)


@dataclass(frozen=True)
class ExperimentResult:
    run_dir: Path
    report_path: Path


def run_experiment(config: dict) -> ExperimentResult:
    seed = int(config.get("random_seed", 0))
    rng_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = config.get("run_name", "run")
    run_dir = Path(config.get("artifacts_dir", "artifacts/runs")) / f"{rng_stamp}-{run_name}"
    plot_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=False)
    plot_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "resolved_config.json")

    if config["dataset"]["kind"] != "synthetic":
        raise NotImplementedError(
            "V1 only runs the synthetic dataset backend. Use inspect-dataset for GRABMyo."
        )

    recordings = generate_synthetic_recordings(config)
    dataset = window_recordings(
        recordings,
        window_ms=int(config["windowing"]["window_ms"]),
        stride_ms=int(config["windowing"]["stride_ms"]),
    )
    subjects = dataset.groups("subject_id")
    sessions = dataset.groups("session_id")
    splits = subject_group_kfold(
        dataset.y,
        subjects,
        n_splits=int(config["split"]["n_splits"]),
    )

    split_audit_path = run_dir / "split_audit.csv"
    _write_split_audit(split_audit_path, splits, subjects, sessions, config)

    all_results: dict[str, dict] = {}
    metrics_rows = []
    for model_name in config["models"]:
        aggregate_true = []
        aggregate_pred = []
        aggregate_proba = []
        robustness_aggregates = {
            scenario["name"]: {"true": [], "pred": [], "proba": []}
            for scenario in config.get("robustness", [])
        }
        fold_metrics = []

        for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
            assert_no_group_overlap(train_idx, test_idx, subjects)
            fit_idx, calibration_idx = split_train_calibration_by_group(
                train_idx,
                subjects,
                calibration_fraction=float(config["split"]["calibration_fraction"]),
                random_seed=seed + fold_idx,
            )
            if not np.array_equal(fit_idx, calibration_idx):
                assert_no_group_overlap(fit_idx, calibration_idx, subjects)

            pipeline = build_model_pipeline(
                model_name=model_name,
                sampling_rate_hz=int(config["dataset"]["sampling_rate_hz"]),
                feature_config=config.get("features", {}),
                random_seed=seed,
            )
            pipeline.fit(dataset.X[fit_idx], dataset.y[fit_idx])
            calibrated = CalibratedClassifierCV(
                estimator=FrozenEstimator(pipeline),
                method="sigmoid",
                cv=None,
            )
            calibrated.fit(dataset.X[calibration_idx], dataset.y[calibration_idx])

            proba = calibrated.predict_proba(dataset.X[test_idx])
            pred = np.argmax(proba, axis=1)
            metrics = evaluate_classification(
                dataset.y[test_idx], pred, proba, dataset.labels
            )
            metrics["fold"] = fold_idx
            metrics["train_fit_subjects"] = sorted(set(subjects[fit_idx]))
            metrics["calibration_subjects"] = sorted(set(subjects[calibration_idx]))
            metrics["outer_test_subjects"] = sorted(set(subjects[test_idx]))
            fold_metrics.append(metrics)
            metrics_rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "multiclass_brier": metrics["multiclass_brier"],
                    "expected_calibration_error": metrics[
                        "expected_calibration_error"
                    ],
                    "train_fit_subjects": " ".join(metrics["train_fit_subjects"]),
                    "calibration_subjects": " ".join(metrics["calibration_subjects"]),
                    "outer_test_subjects": " ".join(metrics["outer_test_subjects"]),
                }
            )

            aggregate_true.append(dataset.y[test_idx])
            aggregate_pred.append(pred)
            aggregate_proba.append(proba)

            for scenario in config.get("robustness", []):
                corrupted = _apply_robustness_scenario(
                    dataset.X[test_idx],
                    scenario,
                    random_seed=seed + fold_idx,
                )
                corrupted_proba = calibrated.predict_proba(corrupted)
                corrupted_pred = np.argmax(corrupted_proba, axis=1)
                rows = robustness_aggregates[scenario["name"]]
                rows["true"].append(dataset.y[test_idx])
                rows["pred"].append(corrupted_pred)
                rows["proba"].append(corrupted_proba)

        y_true = np.concatenate(aggregate_true)
        y_pred = np.concatenate(aggregate_pred)
        y_proba = np.concatenate(aggregate_proba)
        aggregate_metrics = evaluate_classification(y_true, y_pred, y_proba, dataset.labels)
        abstention = abstention_curve(
            y_true,
            y_proba,
            config.get("abstention_thresholds", [0.5, 0.7, 0.9]),
            labels=dataset.labels,
        )
        robustness_results = _evaluate_robustness(
            robustness_aggregates,
            aggregate_metrics,
            dataset.labels,
        )

        confusion_path = plot_dir / f"{model_name}-confusion.png"
        calibration_path = plot_dir / f"{model_name}-calibration.png"
        abstention_path = plot_dir / f"{model_name}-abstention.png"
        plot_confusion_matrix(
            np.array(aggregate_metrics["confusion_matrix"]),
            dataset.labels,
            confusion_path,
            title=f"{model_name} confusion matrix",
        )
        bin_confidence, bin_accuracy, _ = calibration_bins(y_true, y_proba)
        plot_calibration(
            bin_confidence,
            bin_accuracy,
            calibration_path,
            title=f"{model_name} calibration",
        )
        plot_abstention(
            abstention,
            abstention_path,
            title=f"{model_name} confidence abstention",
        )

        all_results[model_name] = {
            "fold_metrics": fold_metrics,
            "aggregate_metrics": aggregate_metrics,
            "abstention": abstention,
            "robustness": robustness_results,
            "plots": {
                "confusion_matrix": str(confusion_path.relative_to(run_dir)),
                "calibration": str(calibration_path.relative_to(run_dir)),
                "abstention": str(abstention_path.relative_to(run_dir)),
            },
        }

    _write_metrics_csv(run_dir / "metrics.csv", metrics_rows)
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(all_results, handle, indent=2)
    versions = collect_versions()
    with (run_dir / "package_versions.json").open("w", encoding="utf-8") as handle:
        json.dump(versions, handle, indent=2, sort_keys=True)

    report_path = run_dir / "report.md"
    write_report(
        report_path=report_path,
        config=config,
        dataset=dataset,
        results=all_results,
        split_audit_path=split_audit_path,
        versions=versions,
    )
    return ExperimentResult(run_dir=run_dir, report_path=report_path)


def _evaluate_robustness(
    robustness_aggregates: dict,
    clean_metrics: dict,
    labels: tuple[str, ...],
) -> dict:
    robustness_results = {}
    for scenario_name, scenario_rows in robustness_aggregates.items():
        corrupted_true = np.concatenate(scenario_rows["true"])
        corrupted_pred = np.concatenate(scenario_rows["pred"])
        corrupted_proba = np.concatenate(scenario_rows["proba"])
        corrupted_metrics = evaluate_classification(
            corrupted_true,
            corrupted_pred,
            corrupted_proba,
            labels,
        )
        robustness_results[scenario_name] = {
            "metrics": corrupted_metrics,
            "delta_balanced_accuracy": float(
                corrupted_metrics["balanced_accuracy"]
                - clean_metrics["balanced_accuracy"]
            ),
            "delta_macro_f1": float(
                corrupted_metrics["macro_f1"] - clean_metrics["macro_f1"]
            ),
            "delta_ece": float(
                corrupted_metrics["expected_calibration_error"]
                - clean_metrics["expected_calibration_error"]
            ),
        }
    return robustness_results


def _apply_robustness_scenario(
    X: np.ndarray, scenario: dict, random_seed: int
) -> np.ndarray:
    kind = scenario["kind"]
    if kind == "drop_channels":
        return drop_channels(X, scenario["channels"])
    if kind == "additive_noise_snr":
        return add_sensor_noise_snr(X, float(scenario["snr_db"]), random_seed=random_seed)
    if kind == "channel_gain":
        gains = {int(channel): float(gain) for channel, gain in scenario["gains"].items()}
        return apply_channel_gain(X, gains)
    raise ValueError(f"Unknown robustness scenario kind: {kind}")


def _write_split_audit(
    path: Path,
    splits: list[tuple[np.ndarray, np.ndarray]],
    subjects: np.ndarray,
    sessions: np.ndarray,
    config: dict,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["fold", "role", "subjects", "sessions", "n_windows"],
        )
        writer.writeheader()
        for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
            fit_idx, calibration_idx = split_train_calibration_by_group(
                train_idx,
                subjects,
                calibration_fraction=float(config["split"]["calibration_fraction"]),
                random_seed=int(config.get("random_seed", 0)) + fold_idx,
            )
            for role, idx in [
                ("train_fit", fit_idx),
                ("calibration", calibration_idx),
                ("outer_test", test_idx),
            ]:
                writer.writerow(
                    {
                        "fold": fold_idx,
                        "role": role,
                        "subjects": " ".join(sorted(set(subjects[idx]))),
                        "sessions": " ".join(sorted(set(sessions[idx]))),
                        "n_windows": len(idx),
                    }
                )


def _write_metrics_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "model",
            "fold",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "multiclass_brier",
            "expected_calibration_error",
            "train_fit_subjects",
            "calibration_subjects",
            "outer_test_subjects",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
