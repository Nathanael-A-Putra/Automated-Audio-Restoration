"""Audio file input/output helpers."""

from pathlib import Path
import numpy as np
import soundfile as sf


def load_audio(path: str | Path) -> tuple[np.ndarray, int, dict]:
    """Load audio as float64 with shape (frames, channels)."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Audio file not found: {source}")
    audio, sample_rate = sf.read(source, dtype="float64", always_2d=True)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {source}")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or infinite samples.")
    info = sf.info(source)
    metadata = {
        "name": source.name,
        "format": info.format,
        "subtype": info.subtype,
        "channels": int(info.channels),
        "frames": int(info.frames),
        "sample_rate": int(info.samplerate),
        "duration_seconds": float(info.duration),
    }
    return audio, int(sample_rate), metadata


def save_audio(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a finite (frames, channels) array to a WAV file."""
    destination = Path(path)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("audio must be a non-empty 1D or 2D array.")
    if not np.all(np.isfinite(data)):
        raise ValueError("Audio contains NaN or infinite samples.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, data, sample_rate, format="WAV", subtype="PCM_24")
