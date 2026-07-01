from __future__ import annotations

import numpy as np

from .schema import Recording


def generate_synthetic_recordings(config: dict) -> list[Recording]:
    """Generate deterministic mock EMG with subject/session shifts.

    The signal is not a physiological simulator. It is structured enough to
    exercise the benchmark: gestures have different amplitudes/frequencies,
    subjects have different channel gains and electrode-like pattern shifts,
    and sessions drift slightly. The subject shifts intentionally make the
    synthetic subject-independent task non-trivial, so perfect scores should
    not be expected or treated as evidence about real EMG.
    """

    rng = np.random.default_rng(config.get("random_seed", 0))
    dataset_cfg = config["dataset"]
    gestures = list(dataset_cfg["gestures"])
    n_subjects = int(dataset_cfg["n_subjects"])
    n_sessions = int(dataset_cfg["n_sessions"])
    n_trials = int(dataset_cfg["n_trials_per_gesture"])
    n_channels = int(dataset_cfg["n_channels"])
    fs = int(dataset_cfg["sampling_rate_hz"])
    trial_seconds = float(dataset_cfg["trial_seconds"])
    n_samples = int(round(fs * trial_seconds))
    channel_names = tuple(f"emg_{i + 1}" for i in range(n_channels))
    t = np.arange(n_samples) / fs

    recordings: list[Recording] = []
    gesture_profiles = _gesture_profiles(len(gestures), n_channels, rng)

    for subject_idx in range(n_subjects):
        subject_id = f"S{subject_idx + 1:02d}"
        subject_gain = rng.normal(1.0, 0.12, size=n_channels)
        subject_phase = rng.uniform(0, 2 * np.pi, size=n_channels)
        subject_pattern_shift = rng.integers(-1, 2)
        subject_mix = np.eye(n_channels) + rng.normal(0, 0.035, size=(n_channels, n_channels))

        for session_idx in range(n_sessions):
            session_id = f"D{session_idx + 1:02d}"
            session_gain = 1.0 + 0.08 * session_idx + rng.normal(0, 0.03, size=n_channels)
            session_noise = 0.04 + 0.015 * session_idx

            for gesture_id, gesture_name in enumerate(gestures):
                amplitude, frequency, active_channels = gesture_profiles[gesture_id]
                active_channels = np.roll(active_channels, subject_pattern_shift)
                for trial_idx in range(n_trials):
                    trial_id = f"T{trial_idx + 1:02d}"
                    emg = rng.normal(0, session_noise, size=(n_samples, n_channels))
                    envelope = 0.55 + 0.35 * np.sin(2 * np.pi * 0.8 * t + trial_idx)
                    trial_gain = rng.normal(1.0, 0.10, size=n_channels)
                    trial_frequency_jitter = rng.normal(0.0, 1.5, size=n_channels)

                    for channel_idx in range(n_channels):
                        active_weight = active_channels[channel_idx]
                        channel_frequency = max(
                            4.0, frequency[channel_idx] + trial_frequency_jitter[channel_idx]
                        )
                        carrier = np.sin(
                            2 * np.pi * channel_frequency * t
                            + subject_phase[channel_idx]
                        )
                        harmonic = 0.35 * np.sin(
                            2 * np.pi * (channel_frequency * 1.8) * t
                        )
                        emg[:, channel_idx] += (
                            amplitude[channel_idx]
                            * active_weight
                            * subject_gain[channel_idx]
                            * session_gain[channel_idx]
                            * trial_gain[channel_idx]
                            * envelope
                            * (carrier + harmonic)
                        )

                    emg = emg @ subject_mix
                    recordings.append(
                        Recording(
                            emg=emg.astype(np.float64),
                            sampling_rate_hz=fs,
                            subject_id=subject_id,
                            session_id=session_id,
                            trial_id=f"{subject_id}_{session_id}_{gesture_name}_{trial_id}",
                            gesture_id=gesture_id,
                            gesture_name=gesture_name,
                            channel_names=channel_names,
                            source="synthetic",
                        )
                    )

    return recordings


def _gesture_profiles(
    n_gestures: int, n_channels: int, rng: np.random.Generator
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    profiles = []
    for gesture_idx in range(n_gestures):
        if gesture_idx == 0:
            amplitude = np.full(n_channels, 0.06)
            frequency = np.full(n_channels, 12.0)
            active = np.full(n_channels, 0.25)
        else:
            center = (gesture_idx - 1) * max(1, n_channels // max(1, n_gestures - 1))
            channel_axis = np.arange(n_channels)
            active = np.exp(-0.5 * ((channel_axis - center) / 2.2) ** 2)
            active = 0.25 + active / max(active.max(), 1e-12)
            amplitude = rng.uniform(0.18, 0.48, size=n_channels)
            frequency = rng.uniform(16, 45, size=n_channels) + gesture_idx * 2
        profiles.append((amplitude, frequency, active))
    return profiles
