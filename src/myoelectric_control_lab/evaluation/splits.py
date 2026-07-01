from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold


def subject_group_kfold(
    y: np.ndarray, subjects: np.ndarray, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_subjects = np.unique(subjects)
    if len(unique_subjects) < 2:
        raise ValueError("At least two subjects are required for subject-independent splits")
    actual_splits = min(n_splits, len(unique_subjects))
    splitter = GroupKFold(n_splits=actual_splits)
    return list(splitter.split(np.zeros(len(y)), y, groups=subjects))


def split_train_calibration_by_group(
    train_indices: np.ndarray,
    groups: np.ndarray,
    calibration_fraction: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split outer-training rows into fit and calibration groups.

    The split is group-disjoint to avoid calibrating on windows from the same
    subject/session group used to fit the classifier. The number of calibration
    groups is rounded down for small training sets so a 3-subject outer train
    split keeps two subjects for fitting and one for calibration.
    """

    train_groups = groups[train_indices]
    unique_groups = np.unique(train_groups)
    if len(unique_groups) < 2:
        return train_indices, train_indices

    n_calibration_groups = int(np.floor(len(unique_groups) * calibration_fraction))
    n_calibration_groups = min(max(1, n_calibration_groups), len(unique_groups) - 1)
    rng = np.random.default_rng(random_seed)
    calibration_groups = set(
        rng.choice(unique_groups, size=n_calibration_groups, replace=False).tolist()
    )
    is_calibration = np.array([group in calibration_groups for group in train_groups])
    fit_indices = train_indices[~is_calibration]
    calibration_indices = train_indices[is_calibration]
    return fit_indices, calibration_indices


def assert_no_group_overlap(
    train_indices: np.ndarray, test_indices: np.ndarray, groups: np.ndarray
) -> None:
    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])
    overlap = train_groups.intersection(test_groups)
    if overlap:
        raise AssertionError(f"Group leakage detected: {sorted(overlap)}")
