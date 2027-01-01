"""Command-line interface."""

import argparse
import json
from pathlib import Path

from .audio_io import load_audio
from .analysis import analyse_audio
from .pipeline import restore_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aarp", description="Dialogue audio analysis and restoration.")
    sub = parser.add_subparsers(dest="command", required=True)

    analyse = sub.add_parser("analyse", help="Analyse an audio file without modifying it.")
    analyse.add_argument("input", type=Path)

    restore = sub.add_parser("restore", help="Restore an audio file and write a JSON report.")
    restore.add_argument("input", type=Path)
    restore.add_argument("--output", type=Path, required=True)
    restore.add_argument("--highpass", type=float, default=75.0,
                         help="High-pass cutoff in Hz; use --no-highpass to disable.")
    restore.add_argument("--no-highpass", action="store_true")
    restore.add_argument("--noise-reduction-db", type=float, default=8.0,
                         help="Spectral gate maximum attenuation, 0–60 dB.")
    restore.add_argument("--no-denoise", action="store_true")
    restore.add_argument("--gate-floor-db", type=float, default=-72.0)
    restore.add_argument("--peak-ceiling-dbfs", type=float, default=-1.0)
    restore.add_argument("--no-normalize", action="store_true")
    restore.add_argument("--no-dc-removal", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "analyse":
        audio, sr, metadata = load_audio(args.input)
        print(json.dumps({"metadata": metadata, "analysis": analyse_audio(audio, sr)}, indent=2))
        return

    report = restore_file(
        args.input, args.output,
        highpass_hz=None if args.no_highpass else args.highpass,
        denoise_reduction_db=None if args.no_denoise else args.noise_reduction_db,
        gate_floor_db=args.gate_floor_db,
        peak_ceiling_dbfs=None if args.no_normalize else args.peak_ceiling_dbfs,
        remove_dc=not args.no_dc_removal,
    )
    print(f"Restored audio: {args.output}")
    print(f"JSON report: {args.output}.report.json")
    print(f"Output sample peak: {report['output']['analysis']['sample_peak_dbfs']:.2f} dBFS")


if __name__ == "__main__":
    main()
