from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def abstention_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: list[float],
    labels: tuple[str, ...] | None = None,
) -> list[dict]:
    confidence = np.max(y_proba, axis=1)
    y_pred = np.argmax(y_proba, axis=1)
    rows = []
    for threshold in thresholds:
        covered = confidence >= threshold
        coverage = float(np.mean(covered))
        if np.any(covered):
            accuracy = float(accuracy_score(y_true[covered], y_pred[covered]))
            macro_f1 = float(
                f1_score(y_true[covered], y_pred[covered], average="macro", zero_division=0)
            )
        else:
            accuracy = None
            macro_f1 = None
        row = {
            "threshold": float(threshold),
            "coverage": coverage,
            "abstention_rate": float(1.0 - coverage),
            "covered_accuracy": accuracy,
            "covered_macro_f1": macro_f1,
        }
        if labels is not None:
            row["per_gesture_abstention_rate"] = {
                labels[class_idx]: float(1.0 - np.mean(covered[y_true == class_idx]))
                if np.any(y_true == class_idx)
                else None
                for class_idx in range(len(labels))
            }
        rows.append(row)
    return rows
