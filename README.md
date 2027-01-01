# Automated Audio Restoration Pipeline

A modular Python command-line tool for **measurement-led dialogue cleanup**. It analyses a recording, applies configurable baseline restoration processes, writes a restored WAV, and produces a JSON report containing before/after measurements and processing settings.

> **Project status:** early-stage portfolio project. The algorithms are intentionally transparent baseline DSP implementations, not a replacement for iZotope RX or a fully automatic forensic restoration system. Always audition results and retain the original.

## Features

- Read and write WAV and other formats supported by `soundfile`/libsndfile.
- Analyse duration, sample rate, channel count, sample peak, RMS, DC offset, clipping ratio, and a robust quiet-frame noise estimate.
- Apply optional DC removal, Butterworth high-pass filtering, and a conservative STFT spectral gate.
- Optional peak normalization with a configurable ceiling.
- Preserve mono/stereo channel layout and source sample rate.
- Export a JSON report with input/output measurements and configuration.
- Unit tests use generated signals; no private recordings are included.

## Requirements

- Python 3.10+
- macOS, Linux, or Windows
- `pip`

## Install

```bash
git clone https://github.com/YOUR-USERNAME/automated-audio-restoration.git
cd automated-audio-restoration

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Quick start

Analyse a file without processing:

```bash
aarp analyse examples/sample.wav
```

Run the default dialogue restoration chain:

```bash
aarp restore examples/sample.wav --output output/restored.wav
```

Configure the processing:

```bash
aarp restore input.wav \
  --output output/cleaned.wav \
  --highpass 75 \
  --noise-reduction-db 8 \
  --gate-floor-db -72 \
  --peak-ceiling-dbfs -1.0
```

Disable a stage when it is not appropriate:

```bash
aarp restore input.wav --output output/cleaned.wav --no-highpass --no-denoise
```

Use `aarp --help`, `aarp analyse --help`, and `aarp restore --help` for all options.

If the `aarp` command is not found, use the module form:

```bash
python -m restoration.cli analyse examples/sample.wav
```

## Processing stages

1. **DC removal**: subtracts each channel's mean.
2. **High-pass filter**: zero-phase Butterworth filtering to attenuate low-frequency rumble. Choose the cutoff based on the speaker and recording; too high a cutoff thins the voice.
3. **Spectral gate**: estimates a noise profile from low-energy STFT frames and applies frequency-dependent attenuation. It is not speech-aware and can create musical noise or damage quiet consonants. Use conservative reduction and listen carefully.
4. **Peak normalization**: applies a static gain to reach the requested sample-peak ceiling. It does not perform loudness normalization or limiting.

The spectral gate's reported noise estimate is a diagnostic heuristic, not a standardized measurement of acoustic noise reduction. Clipping detection is based on samples near digital full scale; it cannot reliably detect analogue overload that occurred before digitization.

## Example output

```text
output/
├── restored.wav
└── restored.report.json
```

The JSON report includes input and output analysis, processing configuration, and a note describing the limitations of the measurements.

## Development

```bash
pytest
ruff check .
```

Tests generate deterministic synthetic audio and verify signal properties, file I/O, and pipeline behaviour.

## Roadmap

- Voice activity detection to improve noise-profile selection.
- Better transient/click detection and repair.
- True-peak measurement using oversampling.
- LUFS measurement and optional loudness targeting.
- A/B listening and objective regression fixtures.
- Optional GUI for batch processing.