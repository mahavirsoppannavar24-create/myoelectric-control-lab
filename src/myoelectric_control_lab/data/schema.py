from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Recording:
    emg: np.ndarray
    sampling_rate_hz: int
    subject_id: str
    session_id: str
    trial_id: str
    gesture_id: int
    gesture_name: str
    channel_names: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class WindowedDataset:
    X: np.ndarray
    y: np.ndarray
    labels: tuple[str, ...]
    metadata: list[dict[str, Any]]

    def groups(self, key: str) -> np.ndarray:
        return np.array([row[key] for row in self.metadata])

