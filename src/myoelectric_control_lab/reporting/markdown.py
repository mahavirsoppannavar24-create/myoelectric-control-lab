from __future__ import annotations

from pathlib import Path

from ..data.schema import WindowedDataset


def write_report(
    report_path: Path,
    config: dict,
    dataset: WindowedDataset,
    results: dict,
    split_audit_path: Path,
    versions: dict,
) -> None:
    is_synthetic = config["dataset"]["kind"] == "synthetic"
    result_heading = (
        "Synthetic Pipeline Check Results" if is_synthetic else "Baseline Results"
    )
    lines = [
        "# Myoelectric Control Lab Report",
        "",
        "## Summary",
        "",
        "This run is an offline EMG gesture-recognition benchmark workflow. It is not a medical device, "
        "not a real-time prosthetic controller, and not evidence of clinical prosthesis safety.",
        "",
        f"- Dataset backend: `{config['dataset']['kind']}`",
        f"- Windows: {len(dataset.y)}",
        f"- Gestures: {', '.join(dataset.labels)}",
        f"- Split method: `{config['split']['method']}`",
        f"- Split audit: `{split_audit_path.name}`",
        "",
    ]

    if is_synthetic:
        lines.extend(
            [
                "## Data Card",
                "",
                "This run used synthetic mock EMG generated for software validation. The signals are "
                "structured enough to test windowing, subject grouping, feature extraction, model "
                "training, calibration, abstention, and paired corruption evaluation. They are not "
                "GRABMyo recordings and should not be interpreted as scientific evidence about real "
                "users, prostheses, or clinical performance.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Data Card",
                "",
                "This run used local EMG data. Verify the dataset license, participant population, "
                "gesture protocol, sessions, and preprocessing before interpreting results.",
                "",
            ]
        )

    lines.extend(
        [
            "## Experiment Setup",
            "",
            f"- Models: {', '.join(config['models'])}",
            f"- Window length: {config['windowing']['window_ms']} ms",
            f"- Window stride: {config['windowing']['stride_ms']} ms",
            "- Outer evaluation is subject-independent: the outer test subject is not used for "
            "feature scaling, imputation, classifier fitting, or calibration.",
            "- Calibration uses held-out training-side subjects where available. See `split_audit.csv` "
            "for train-fit, calibration, and outer-test subjects per fold.",
            "- Sessions are present in the synthetic data, but this v1 experiment does not hold out "
            "entire sessions as a cross-day/session-drift test.",
            "- Zero-crossing and slope-sign thresholds are amplitude-unit sensitive; real dataset "
            "loaders must document raw units and preprocessing before interpreting these features.",
            "",
            f"## {result_heading}",
            "",
            "| Model | Accuracy | Balanced Accuracy | Macro F1 | Brier | ECE |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for model_name, model_results in results.items():
        metrics = model_results["aggregate_metrics"]
        lines.append(
            f"| {model_name} | {metrics['accuracy']:.3f} | "
            f"{metrics['balanced_accuracy']:.3f} | {metrics['macro_f1']:.3f} | "
            f"{metrics['multiclass_brier']:.3f} | "
            f"{metrics['expected_calibration_error']:.3f} |"
        )

    if is_synthetic:
        lines.extend(
            [
                "",
                "These numbers show that the software pipeline is internally consistent on synthetic "
                "data. They are not GRABMyo baseline results.",
            ]
        )

    lines.extend(["", "## Calibration And Abstention", ""])
    for model_name, model_results in results.items():
        strictest = model_results["abstention"][-1]
        lines.extend(
            [
                f"### {model_name}",
                "",
                f"- Confusion matrix: `{model_results['plots']['confusion_matrix']}`",
                f"- Calibration plot: `{model_results['plots']['calibration']}`",
                f"- Abstention plot: `{model_results['plots']['abstention']}`",
                "- Covered accuracy is selective accuracy on non-abstained windows; it is not a "
                "safety guarantee.",
                "",
                "| Threshold | Coverage | Abstention Rate | Covered Accuracy | Covered Macro F1 |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for row in model_results["abstention"]:
            acc = "n/a" if row["covered_accuracy"] is None else f"{row['covered_accuracy']:.3f}"
            f1 = "n/a" if row["covered_macro_f1"] is None else f"{row['covered_macro_f1']:.3f}"
            lines.append(
                f"| {row['threshold']:.2f} | {row['coverage']:.3f} | "
                f"{row['abstention_rate']:.3f} | {acc} | {f1} |"
            )
        if "per_gesture_abstention_rate" in strictest:
            per_gesture = ", ".join(
                f"{gesture}: {rate:.3f}"
                for gesture, rate in strictest["per_gesture_abstention_rate"].items()
                if rate is not None
            )
            lines.extend(
                [
                    "",
                    f"Per-gesture abstention at threshold {strictest['threshold']:.2f}: {per_gesture}",
                ]
            )
        lines.append("")

    if config.get("robustness"):
        lines.extend(
            [
                "## Sensor Robustness Checks",
                "",
                "Corruptions are applied only to the outer test windows after the clean model and "
                "calibrator are fit. Each corrupted result is paired against the same clean held-out "
                "windows, so deltas reflect degradation under that specific perturbation.",
                "",
                "| Model | Scenario | Balanced Accuracy | Delta Balanced Accuracy | Macro F1 | Delta Macro F1 | Delta ECE |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for model_name, model_results in results.items():
            for scenario_name, scenario_results in model_results["robustness"].items():
                metrics = scenario_results["metrics"]
                lines.append(
                    f"| {model_name} | {scenario_name} | "
                    f"{metrics['balanced_accuracy']:.3f} | "
                    f"{scenario_results['delta_balanced_accuracy']:.3f} | "
                    f"{metrics['macro_f1']:.3f} | "
                    f"{scenario_results['delta_macro_f1']:.3f} | "
                    f"{scenario_results['delta_ece']:.3f} |"
                )
        lines.append("")

    lines.extend(
        [
            "## Failure Analysis",
            "",
            "Review the confusion-matrix plots and per-gesture recall in `metrics.json` to identify "
            "which gestures are confused first. Robustness deltas in this report are controlled "
            "software checks on synthetic data, not a substitute for real sensor-shift experiments.",
            "",
            "## Limitations",
            "",
            "- Synthetic demo data is only for software validation.",
            "- The real GRABMyo parser is not implemented in v1.",
            "- Cross-day/session-drift experiments are not implemented in v1.",
            "- Robustness checks cover simple flatline-channel, additive-noise, and gain-scaling "
            "perturbations; they do not model full electrode displacement or socket/contact dynamics.",
            "- Offline classification metrics do not validate real-time prosthetic safety, comfort, "
            "latency, fatigue behavior, socket fit, electrode shift, or clinical performance.",
            "",
            "## Package Versions",
            "",
        ]
    )
    for name, value in versions.items():
        lines.append(f"- `{name}`: `{value}`")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
