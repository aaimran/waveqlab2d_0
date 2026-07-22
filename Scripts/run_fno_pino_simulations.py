#!/usr/bin/env python3
"""Run the FNO/PINO input dataset with restart-safe output generation.

The FNO and PINO input designs are physically identical. By default each
unique case is simulated once into FNO/train-output or FNO/test-output and a
relative PINO symlink is created. This avoids duplicate solver work and data.
Use --fno-only to defer PINO links until later.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "venv" / "bin" / "python"
RUNNER = ROOT / "auxiliary" / "run_fno_pino_dataset.py"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate WaveQLab2D outputs for the FNO/PINO pilot inputs.")
    parser.add_argument(
        "--np",
        type=int,
        default=8,
        metavar="N",
        help="Number of solver/Numba threads per simulation (default: 8).",
    )
    parser.add_argument(
        "--fno-only",
        action="store_true",
        help="Generate FNO outputs without creating corresponding PINO links.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        metavar="N",
        help="Process at most N manifest entries; useful for smoke tests.",
    )
    args = parser.parse_args()

    if args.np < 1:
        parser.error("--np must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not PYTHON.is_file():
        parser.error(f"solver environment not found: {PYTHON}")
    if not RUNNER.is_file():
        parser.error(f"dataset runner not found: {RUNNER}")

    command = [str(PYTHON), "-u", str(RUNNER), "--threads", str(args.np)]
    if args.fno_only:
        command.append("--fno-only")
    if args.limit is not None:
        command.extend(("--limit", str(args.limit)))

    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())

