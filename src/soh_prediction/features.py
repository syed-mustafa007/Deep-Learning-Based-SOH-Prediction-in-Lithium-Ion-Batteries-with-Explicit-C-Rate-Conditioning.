"""Multi-domain feature extraction for fixed-length battery sensor sequences.

Input signals are voltage, current and temperature. The output channel layout is:
    0..23  : 8 time-domain channels per physical signal (V, I, T)
    24..41 : 6 short-time spectral-band channels per physical signal (V, I, T)
    42     : C-rate, repeated over the sequence length

The feature construction is a reproducible reference implementation. The
project report specifies 24 time-domain + 18 frequency-domain + 1 C-rate
channels, but does not specify every individual feature formula.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import stft

SIGNAL_NAMES = ("voltage_v", "current_a", "temperature_c")
TIME_FEATURES_PER_SIGNAL = 8
FREQUENCY_BANDS_PER_SIGNAL = 6
N_FEATURES = 43


def _rolling_statistics(signal: np.ndarray, window: int = 5) -> tuple[np.ndarray, ...]:
    """Return moving mean, std, min and max with edge-preserving padding."""
    left = window // 2
    right = window - 1 - left
    padded = np.pad(signal, (left, right), mode="edge")
    windows = sliding_window_view(padded, window_shape=window)
    return (
        windows.mean(axis=-1),
        windows.std(axis=-1),
        windows.min(axis=-1),
        windows.max(axis=-1),
    )


def _time_domain_features(signal: np.ndarray) -> np.ndarray:
    """Create eight per-time-step descriptors for one sensor signal."""
    gradient = np.gradient(signal)
    second_gradient = np.gradient(gradient)
    rolling_mean, rolling_std, rolling_min, rolling_max = _rolling_statistics(signal)
    return np.vstack(
        (
            signal,
            gradient,
            rolling_mean,
            rolling_std,
            rolling_min,
            rolling_max,
            np.abs(gradient),
            second_gradient,
        )
    )


def _frequency_domain_features(signal: np.ndarray, n_bands: int = 6) -> np.ndarray:
    """Create six time-aligned spectral-band magnitude channels via STFT."""
    sequence_length = signal.size
    nperseg = min(16, sequence_length)
    noverlap = max(0, nperseg - 4)
    frequencies, frame_times, spectrum = stft(
        signal,
        fs=1.0,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=max(32, nperseg),
        boundary=None,
        padded=False,
    )
    del frequencies  # Band indices, rather than physical frequency labels, are used.
    magnitude = np.abs(spectrum)
    bins = np.array_split(np.arange(magnitude.shape[0]), n_bands)
    band_frames = np.vstack([magnitude[index].mean(axis=0) for index in bins])

    if frame_times.size == 1:
        return np.repeat(band_frames, sequence_length, axis=1)

    source_positions = np.linspace(0.0, 1.0, frame_times.size)
    target_positions = np.linspace(0.0, 1.0, sequence_length)
    aligned = np.vstack(
        [np.interp(target_positions, source_positions, row) for row in band_frames]
    )
    return aligned


def extract_multidomain_features(
    signals: Mapping[str, np.ndarray] | np.ndarray,
    c_rate: float,
) -> np.ndarray:
    """Return a finite ``(43, T)`` feature matrix for one sensor sequence.

    Args:
        signals: Either a mapping with ``voltage_v``, ``current_a`` and
            ``temperature_c`` arrays, or a ``(3, T)`` array in that order.
        c_rate: Positive charge/discharge rate in C units (for example 0.5).

    Returns:
        Feature matrix with 43 channels and the same time length as the input.
    """
    if isinstance(signals, Mapping):
        missing = [name for name in SIGNAL_NAMES if name not in signals]
        if missing:
            raise ValueError(f"Missing signal(s): {', '.join(missing)}")
        signal_list = [np.asarray(signals[name], dtype=np.float64).reshape(-1) for name in SIGNAL_NAMES]
    else:
        array = np.asarray(signals, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] != 3:
            raise ValueError("signals array must have shape (3, sequence_length)")
        signal_list = [array[index] for index in range(3)]

    if not np.isfinite(c_rate) or c_rate <= 0:
        raise ValueError("c_rate must be a finite positive value")
    lengths = {signal.size for signal in signal_list}
    if len(lengths) != 1:
        raise ValueError("voltage, current and temperature sequences must have equal length")
    sequence_length = lengths.pop()
    if sequence_length < 8:
        raise ValueError("each sensor sequence must contain at least 8 samples")
    if any(signal.size != sequence_length or not np.isfinite(signal).all() for signal in signal_list):
        raise ValueError("sensor signals must contain only finite numeric values")

    time_channels = np.vstack([_time_domain_features(signal) for signal in signal_list])
    frequency_channels = np.vstack(
        [_frequency_domain_features(signal) for signal in signal_list]
    )
    c_rate_channel = np.full((1, sequence_length), float(c_rate), dtype=np.float64)
    features = np.vstack((time_channels, frequency_channels, c_rate_channel))

    if features.shape != (N_FEATURES, sequence_length):
        raise RuntimeError(f"Internal feature layout error: got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("feature extraction produced non-finite values")
    return features.astype(np.float32)
