import numpy as np
from restoration.filters import highpass_filter


def test_highpass_attenuates_low_frequency_tone():
    sr = 16000
    t = np.arange(sr) / sr
    low = np.sin(2 * np.pi * 40 * t)
    high = np.sin(2 * np.pi * 1000 * t)
    signal = low + high
    filtered = highpass_filter(signal, sr, cutoff_hz=100)
    # Compare RMS of the 40 Hz-only and 1 kHz-only components after filtering.
    low_filtered = highpass_filter(low, sr, cutoff_hz=100)
    high_filtered = highpass_filter(high, sr, cutoff_hz=100)
    assert np.sqrt(np.mean(low_filtered ** 2)) < 0.1
    assert np.sqrt(np.mean(high_filtered ** 2)) > 0.6
    assert len(filtered) == len(signal)
