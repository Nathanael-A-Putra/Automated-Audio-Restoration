"""Linear filtering operations."""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def highpass_filter(audio: np.ndarray, sample_rate: int, cutoff_hz: float = 75.0,
                    order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth high-pass filter."""
    data = np.asarray(audio, dtype=np.float64)
    if sample_rate <= 0 or cutoff_hz <= 0 or cutoff_hz >= sample_rate / 2:
        raise ValueError("cutoff_hz must be between 0 and the Nyquist frequency.")
    if order < 1:
        raise ValueError("order must be at least 1.")
    if data.ndim not in (1, 2) or data.shape[0] < 4:
        raise ValueError("audio must contain at least four samples.")
    sos = butter(order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    try:
        return sosfiltfilt(sos, data, axis=0)
    except ValueError as exc:
        raise ValueError("Audio is too short for zero-phase filtering.") from exc
