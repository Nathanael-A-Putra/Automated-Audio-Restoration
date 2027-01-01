"""Signal measurements used for diagnostics and reporting."""

import numpy as np


def _as_2d(audio: np.ndarray) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.size == 0:
        raise ValueError("audio must be a non-empty 1D or 2D array.")
    if not np.all(np.isfinite(data)):
        raise ValueError("audio contains non-finite samples.")
    return data


def dbfs(value: float, floor_db: float = -120.0) -> float:
    """Convert a linear amplitude to dBFS with a finite floor."""
    if value <= 0:
        return float(floor_db)
    return float(max(20.0 * np.log10(value), floor_db))


def analyse_audio(audio: np.ndarray, sample_rate: int, frame_ms: float = 400.0) -> dict:
    """Return basic measurements. Noise estimate uses the quietest RMS frame."""
    data = _as_2d(audio)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive.")

    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data))))
    dc = np.mean(data, axis=0)
    frame_length = max(1, int(sample_rate * frame_ms / 1000.0))
    frame_rms = []
    for start in range(0, len(data), frame_length):
        frame = data[start:start + frame_length]
        if len(frame):
            frame_rms.append(float(np.sqrt(np.mean(np.square(frame)))))
    quiet_rms = float(np.percentile(frame_rms, 10)) if frame_rms else 0.0
    near_full_scale = np.abs(data) >= 0.999
    return {
        "sample_rate_hz": int(sample_rate),
        "channels": int(data.shape[1]),
        "frames": int(data.shape[0]),
        "duration_seconds": float(data.shape[0] / sample_rate),
        "sample_peak": peak,
        "sample_peak_dbfs": dbfs(peak),
        "rms": rms,
        "rms_dbfs": dbfs(rms),
        "dc_offset_per_channel": [float(x) for x in dc],
        "clipped_sample_count": int(np.count_nonzero(near_full_scale)),
        "clipped_sample_ratio": float(np.mean(near_full_scale)),
        "quiet_frame_rms_estimate": quiet_rms,
        "quiet_frame_estimate_dbfs": dbfs(quiet_rms),
        "measurement_notes": [
            "Quiet-frame RMS is a heuristic, not a calibrated noise-floor measurement.",
            "Clipping detection flags samples at or above 0.999 full scale.",
            "Peak is sample peak; this is not true-peak measurement.",
            "No LUFS measurement is performed.",
        ],
    }
