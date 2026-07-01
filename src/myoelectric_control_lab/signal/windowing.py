from __future__ import annotations

from typing import Any

import numpy as np

from ..data.schema import Recording, WindowedDataset


def window_recordings(
    recordings: list[Recording], window_ms: int, stride_ms: int
) -> WindowedDataset:
    if not recordings:
        raise ValueError("No recordings provided")

    windows: list[np.ndarray] = []
    labels: list[int] = []
    metadata: list[dict[str, Any]] = []
    label_names = {
        recording.gesture_id: recording.gesture_name for recording in recordings
    }

    for recording in recordings:
        fs = recording.sampling_rate_hz
        window_samples = int(round(window_ms * fs / 1000))
        stride_samples = int(round(stride_ms * fs / 1000))
        if window_samples <= 0 or stride_samples <= 0:
            raise ValueError("Window and stride must be positive")
        if recording.emg.ndim != 2:
            raise ValueError("Recording EMG must have shape samples x channels")

        n_samples = recording.emg.shape[0]
        for start in range(0, n_samples - window_samples + 1, stride_samples):
            end = start + window_samples
            windows.append(recording.emg[start:end, :])
            labels.append(recording.gesture_id)
            metadata.append(
                {
                    "subject_id": recording.subject_id,
                    "session_id": recording.session_id,
                    "trial_id": recording.trial_id,
                    "gesture_id": recording.gesture_id,
                    "gesture_name": recording.gesture_name,
                    "start_sample": start,
                    "end_sample": end,
                    "sampling_rate_hz": fs,
                    "source": recording.source,
                }
            )

    ordered_labels = tuple(label_names[idx] for idx in sorted(label_names))
    return WindowedDataset(
        X=np.stack(windows),
        y=np.array(labels, dtype=int),
        labels=ordered_labels,
        metadata=metadata,
    )

