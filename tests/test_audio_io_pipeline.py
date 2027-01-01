import json
import numpy as np
import soundfile as sf
from restoration.audio_io import load_audio, save_audio
from restoration.pipeline import restore_file


def test_load_save_roundtrip(tmp_path):
    path = tmp_path / "source.wav"
    audio = np.column_stack([np.zeros(8000), np.zeros(8000)])
    save_audio(path, audio, 8000)
    loaded, sr, metadata = load_audio(path)
    assert sr == 8000
    assert loaded.shape == (8000, 2)
    assert metadata["channels"] == 2


def test_missing_file_raises(tmp_path):
    try:
        load_audio(tmp_path / "missing.wav")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")


def test_restore_writes_audio_and_json_report(tmp_path):
    sr = 16000
    t = np.arange(sr * 2) / sr
    voice_like = 0.2 * np.sin(2 * np.pi * 180 * t)
    noise = 0.01 * np.random.default_rng(7).normal(size=len(t))
    source = tmp_path / "source.wav"
    destination = tmp_path / "restored.wav"
    sf.write(source, voice_like + noise, sr)

    report = restore_file(source, destination, highpass_hz=60,
                          denoise_reduction_db=6, peak_ceiling_dbfs=-1)
    assert destination.exists()
    report_path = tmp_path / "restored.wav.report.json"
    assert report_path.exists()
    parsed = json.loads(report_path.read_text())
    assert parsed["schema_version"] == "1.0"
    assert report["output"]["analysis"]["sample_peak_dbfs"] <= -0.99
