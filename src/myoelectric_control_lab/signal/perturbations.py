from __future__ import annotations

import numpy as np


def drop_channels(X: np.ndarray, channels: list[int] | tuple[int, ...]) -> np.ndarray:
    corrupted = np.array(X, copy=True)
    corrupted[:, :, list(channels)] = 0.0
    return corrupted


def add_sensor_noise(
    X: np.ndarray, noise_std_fraction: float, random_seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(random_seed)
    scale = np.std(X, axis=(1, 2), keepdims=True)
    noise = rng.normal(0.0, noise_std_fraction * np.maximum(scale, 1e-12), size=X.shape)
    return X + noise


def add_sensor_noise_snr(
    X: np.ndarray, snr_db: float, random_seed: int = 0
) -> np.ndarray:
    """Add per-channel Gaussian noise at a target signal-to-noise ratio.

    This is still a simplified sensor corruption, but it is controlled: every
    channel's noise scale is derived from the clean test signal power.
    """

    rng = np.random.default_rng(random_seed)
    signal_power = np.mean(X**2, axis=(0, 1), keepdims=True)
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(np.maximum(noise_power, 1e-12)), size=X.shape)
    return X + noise


def apply_channel_gain(X: np.ndarray, gains: dict[int, float]) -> np.ndarray:
    corrupted = np.array(X, copy=True)
    for channel_idx, gain in gains.items():
        corrupted[:, :, channel_idx] *= gain
    return corrupted
