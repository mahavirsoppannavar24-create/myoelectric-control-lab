from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    labels: tuple[str, ...],
) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(labels)),
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "multiclass_brier": float(multiclass_brier_score(y_true, y_proba, len(labels))),
        "expected_calibration_error": float(expected_calibration_error(y_true, y_proba)),
        "per_gesture": {
            labels[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(labels))
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=np.arange(len(labels))
        ).tolist(),
    }


def multiclass_brier_score(
    y_true: np.ndarray, y_proba: np.ndarray, n_classes: int
) -> float:
    one_hot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10
) -> float:
    confidence = np.max(y_proba, axis=1)
    prediction = np.argmax(y_proba, axis=1)
    correct = prediction == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if not np.any(in_bin):
            continue
        accuracy = np.mean(correct[in_bin])
        avg_confidence = np.mean(confidence[in_bin])
        ece += np.mean(in_bin) * abs(accuracy - avg_confidence)
    return float(ece)


def calibration_bins(
    y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    confidence = np.max(y_proba, axis=1)
    prediction = np.argmax(y_proba, axis=1)
    correct = prediction == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confidence = []
    bin_accuracy = []
    bin_count = []
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if np.any(in_bin):
            bin_confidence.append(float(np.mean(confidence[in_bin])))
            bin_accuracy.append(float(np.mean(correct[in_bin])))
            bin_count.append(int(np.sum(in_bin)))
    return (
        np.array(bin_confidence),
        np.array(bin_accuracy),
        np.array(bin_count),
    )

