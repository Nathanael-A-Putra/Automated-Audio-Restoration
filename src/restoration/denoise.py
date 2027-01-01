"""Conservative STFT spectral gate for stationary background noise."""

import numpy as np
from scipy.signal import stft, istft


def spectral_gate(audio: np.ndarray, sample_rate: int, reduction_db: float = 8.0,
                  floor_db: float = -72.0, n_fft: int = 1024,
                  hop_length: int | None = None) -> np.ndarray:
    """
    Reduce bins below an automatically estimated noise profile.

    The profile is estimated from the 20th percentile magnitude across time.
    This is a simple spectral gate, not a speech-aware denoiser.
    """
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[0] < n_fft:
        raise ValueError("audio must be 2D or 1D and at least n_fft samples long.")
    if sample_rate <= 0 or not (0 <= reduction_db <= 60):
        raise ValueError("Invalid sample rate or reduction_db (expected 0–60).")
    if floor_db > 0:
        raise ValueError("floor_db must be zero or negative.")
    if n_fft < 64 or n_fft & (n_fft - 1):
        raise ValueError("n_fft must be a power of two and at least 64.")

    hop = hop_length or n_fft // 4
    if not 0 < hop <= n_fft:
        raise ValueError("hop_length must be between 1 and n_fft.")

    output = np.zeros_like(data)
    attenuation_floor = 10.0 ** (floor_db / 20.0)
    minimum_gain = 10.0 ** (-reduction_db / 20.0)

    for channel in range(data.shape[1]):
        _, _, z = stft(data[:, channel], fs=sample_rate, nperseg=n_fft,
                       noverlap=n_fft - hop, boundary="zeros")
        magnitude = np.abs(z)
        noise_profile = np.percentile(magnitude, 20, axis=1, keepdims=True)
        threshold = noise_profile * 1.8
        # Smooth transition avoids a hard binary gate.
        ratio = magnitude / np.maximum(threshold, 1e-12)
        mask = np.clip((ratio - 0.35) / 0.65, 0.0, 1.0)
        gain = minimum_gain + (1.0 - minimum_gain) * mask
        gain = np.maximum(gain, attenuation_floor)
        _, reconstructed = istft(z * gain, fs=sample_rate, nperseg=n_fft,
                                 noverlap=n_fft - hop, input_onesided=True,
                                 boundary=True)
        if len(reconstructed) < len(data):
            reconstructed = np.pad(reconstructed, (0, len(data) - len(reconstructed)))
        output[:, channel] = reconstructed[:len(data)]
    return output
