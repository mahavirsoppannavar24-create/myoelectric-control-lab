from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_confusion_matrix(
    matrix: np.ndarray, labels: tuple[str, ...], path: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_calibration(
    confidence: np.ndarray, accuracy: np.ndarray, path: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="ideal")
    if len(confidence):
        ax.plot(confidence, accuracy, marker="o", label="model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_abstention(rows: list[dict], path: Path, title: str) -> None:
    thresholds = [row["threshold"] for row in rows]
    coverage = [row["coverage"] for row in rows]
    accuracy = [
        np.nan if row["covered_accuracy"] is None else row["covered_accuracy"]
        for row in rows
    ]
    fig, ax1 = plt.subplots(figsize=(6, 5))
    ax1.plot(thresholds, coverage, marker="o", color="tab:blue", label="coverage")
    ax1.set_xlabel("Confidence threshold")
    ax1.set_ylabel("Coverage", color="tab:blue")
    ax1.set_ylim(0, 1.05)
    ax2 = ax1.twinx()
    ax2.plot(thresholds, accuracy, marker="s", color="tab:orange", label="covered acc.")
    ax2.set_ylabel("Accuracy on covered windows", color="tab:orange")
    ax2.set_ylim(0, 1.05)
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

