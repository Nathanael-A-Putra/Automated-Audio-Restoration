"""Orchestrates analysis and restoration stages."""

from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np

from .audio_io import load_audio, save_audio
from .analysis import analyse_audio
from .denoise import spectral_gate
from .filters import highpass_filter


def restore_file(input_path: str | Path, output_path: str | Path, *,
                 highpass_hz: float | None = 75.0,
                 denoise_reduction_db: float | None = 8.0,
                 gate_floor_db: float = -72.0,
                 peak_ceiling_dbfs: float | None = -1.0,
                 remove_dc: bool = True) -> dict:
    """Restore an audio file and write a companion JSON report."""
    audio, sample_rate, metadata = load_audio(input_path)
    before = analyse_audio(audio, sample_rate)
    processed = audio.copy()
    stages = []

    if remove_dc:
        dc = np.mean(processed, axis=0, keepdims=True)
        processed -= dc
        stages.append({"stage": "dc_removal", "enabled": True,
                       "removed_mean_per_channel": dc.flatten().tolist()})

    if highpass_hz is not None:
        processed = highpass_filter(processed, sample_rate, highpass_hz)
        stages.append({"stage": "highpass", "cutoff_hz": highpass_hz, "enabled": True})
    else:
        stages.append({"stage": "highpass", "enabled": False})

    if denoise_reduction_db is not None and denoise_reduction_db > 0:
        processed = spectral_gate(processed, sample_rate, denoise_reduction_db,
                                  gate_floor_db)
        stages.append({"stage": "spectral_gate", "reduction_db": denoise_reduction_db,
                       "floor_db": gate_floor_db, "enabled": True})
    else:
        stages.append({"stage": "spectral_gate", "enabled": False})

    normalization_gain_db = 0.0
    if peak_ceiling_dbfs is not None:
        if peak_ceiling_dbfs > 0:
            raise ValueError("peak_ceiling_dbfs must be <= 0.")
        peak = float(np.max(np.abs(processed)))
        target = 10.0 ** (peak_ceiling_dbfs / 20.0)
        if peak > 0:
            gain = target / peak
            processed *= gain
            normalization_gain_db = float(20.0 * np.log10(gain))
        stages.append({"stage": "peak_normalization",
                       "target_sample_peak_dbfs": peak_ceiling_dbfs, "enabled": True})
    else:
        stages.append({"stage": "peak_normalization", "enabled": False})

    output_path = Path(output_path)
    save_audio(output_path, processed, sample_rate)
    after = analyse_audio(processed, sample_rate)
    report = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": str(input_path), "metadata": metadata, "analysis": before},
        "output": {"path": str(output_path), "analysis": after},
        "processing": {"stages": stages,
                       "normalization_gain_db": normalization_gain_db},
        "limitations": [
            "Spectral gate is a baseline, non-speech-aware algorithm; audition for artefacts.",
            "Noise estimate is heuristic and does not prove a specified dB noise reduction.",
            "Sample peak is not true peak; no LUFS or loudness-range measurement is performed.",
            "Peak normalization is static gain, not limiting or loudness normalization.",
        ],
    }
    report_path = output_path.with_suffix(output_path.suffix + ".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
