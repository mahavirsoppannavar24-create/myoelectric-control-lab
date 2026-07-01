from __future__ import annotations

import numpy as np
from scipy.signal import welch
from sklearn.base import BaseEstimator, TransformerMixin


class EMGFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract interpretable EMG window features.

    Mean absolute value and RMS estimate activation intensity. Waveform length
    captures signal complexity. Zero crossings and slope sign changes capture
    coarse frequency/oscillation structure. Variance captures power. Welch PSD
    features summarize frequency content without keeping the raw time series.
    ZC and SSC thresholds are amplitude-unit sensitive, so real dataset loaders
    must document raw units and preprocessing before interpreting them.
    """

    def __init__(
        self,
        sampling_rate_hz: int = 200,
        zero_crossing_threshold: float = 0.01,
        slope_sign_threshold: float = 0.01,
    ) -> None:
        self.sampling_rate_hz = sampling_rate_hz
        self.zero_crossing_threshold = zero_crossing_threshold
        self.slope_sign_threshold = slope_sign_threshold

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError("Expected X with shape windows x samples x channels")

        mav = np.mean(np.abs(X), axis=1)
        rms = np.sqrt(np.mean(X**2, axis=1))
        variance = np.var(X, axis=1)
        waveform_length = np.sum(np.abs(np.diff(X, axis=1)), axis=1)
        zero_crossings = self._zero_crossings(X)
        slope_sign_changes = self._slope_sign_changes(X)
        freq_features = self._frequency_features(X)

        return np.concatenate(
            [
                mav,
                rms,
                variance,
                waveform_length,
                zero_crossings,
                slope_sign_changes,
                freq_features,
            ],
            axis=1,
        )

    def _zero_crossings(self, X: np.ndarray) -> np.ndarray:
        left = X[:, :-1, :]
        right = X[:, 1:, :]
        sign_change = left * right < 0
        enough_amplitude = np.abs(left - right) >= self.zero_crossing_threshold
        return np.sum(sign_change & enough_amplitude, axis=1)

    def _slope_sign_changes(self, X: np.ndarray) -> np.ndarray:
        diff = np.diff(X, axis=1)
        left = diff[:, :-1, :]
        right = diff[:, 1:, :]
        sign_change = left * right < 0
        enough_slope = np.abs(left - right) >= self.slope_sign_threshold
        return np.sum(sign_change & enough_slope, axis=1)

    def _frequency_features(self, X: np.ndarray) -> np.ndarray:
        nperseg = min(X.shape[1], 128)
        freqs, psd = welch(
            X,
            fs=self.sampling_rate_hz,
            nperseg=nperseg,
            axis=1,
        )
        frequency_resolution = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
        power = np.sum(psd, axis=1) * frequency_resolution
        safe_power = np.maximum(power, 1e-12)
        mean_freq = (
            np.sum(psd * freqs[None, :, None], axis=1) * frequency_resolution
        ) / safe_power

        cdf = np.cumsum(psd, axis=1) / np.maximum(np.sum(psd, axis=1, keepdims=True), 1e-12)
        median_idx = np.argmax(cdf >= 0.5, axis=1)
        median_freq = freqs[median_idx]

        prob = psd / np.maximum(np.sum(psd, axis=1, keepdims=True), 1e-12)
        spectral_entropy = -np.sum(prob * np.log2(np.maximum(prob, 1e-12)), axis=1)
        return np.concatenate([power, mean_freq, median_freq, spectral_entropy], axis=1)
