import numpy as np
import pytest
from restoration.analysis import analyse_audio, dbfs


def test_analysis_reports_basic_measurements():
    sr = 8000
    audio = np.full((sr, 1), 0.5)
    result = analyse_audio(audio, sr)
    assert result["sample_rate_hz"] == sr
    assert result["channels"] == 1
    assert result["duration_seconds"] == pytest.approx(1.0)
    assert result["sample_peak_dbfs"] == pytest.approx(-6.0206, abs=1e-3)
    assert result["dc_offset_per_channel"] == pytest.approx([0.5])


def test_clipping_count_is_detected():
    audio = np.array([0.0, 0.5, 0.999, -1.0])
    result = analyse_audio(audio, 8000)
    assert result["clipped_sample_count"] == 2


def test_invalid_audio_rejected():
    with pytest.raises(ValueError):
        analyse_audio(np.array([]), 48000)


def test_dbfs_zero_uses_floor():
    assert dbfs(0.0) == -120.0
