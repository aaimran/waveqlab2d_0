#!/usr/bin/env python3
"""Generate deterministic train/test input decks for the FNO/PINO pilot.

Outputs
-------
FNO/train-input     192 training + 32 validation input files
FNO/test-input       64 test + 32 out-of-distribution input files
PINO/train-input    matching FNO physical designs
PINO/test-input     matching FNO physical designs

Each directory also receives a manifest.csv. The physical design is shared by
FNO and PINO so comparisons use exactly the same source parameters.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
AUXILIARY = ROOT / "auxiliary"
if str(AUXILIARY) not in sys.path:
    sys.path.insert(0, str(AUXILIARY))

import generate_fno_pino_inputs as generator


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the fixed Gaussian point-source FNO/PINO input dataset.")
    parser.add_argument(
        "--show-layout",
        action="store_true",
        help="Print the generated directory layout after writing the files.",
    )
    args = parser.parse_args()

    generator.main()

    if args.show_layout:
        for model in ("FNO", "PINO"):
            for group in ("train-input", "test-input"):
                directory = ROOT / model / group
                count = sum(1 for _ in directory.glob("*.in"))
                print(f"{directory.relative_to(ROOT)}: {count} input files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

