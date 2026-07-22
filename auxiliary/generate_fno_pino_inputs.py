#!/usr/bin/env python3
"""Generate the fixed source-only FNO/PINO pilot input decks."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE_INPUT = ROOT / "input" / "ps-g_100m_res-el_bc-pml.in"
SEED_SKIP = 32

SPLITS = (
    ("train", 192, "train-input", False),
    ("validation", 32, "train-input", False),
    ("test", 64, "test-input", False),
    ("ood", 32, "test-input", True),
)


def radical_inverse(index: int, base: int) -> float:
    """Return one coordinate of a deterministic Halton sequence."""
    value = 0.0
    factor = 1.0 / base
    while index:
        index, digit = divmod(index, base)
        value += digit * factor
        factor /= base
    return value


def halton(index: int) -> tuple[float, float, float]:
    return tuple(radical_inverse(index, base) for base in (2, 3, 5))


def scale(value: float, lower: float, upper: float) -> float:
    return lower + value * (upper - lower)


def replace_settings(template: str, settings: dict[str, object]) -> str:
    remaining = dict(settings)
    output = []
    for line in template.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                output.append(f"{key} = {remaining.pop(key)}")
                continue
        output.append(line)
    if remaining:
        output.extend(["", "# Generated pilot overrides"])
        output.extend(f"{key} = {value}" for key, value in remaining.items())
    return "\n".join(output) + "\n"


def regular_sample(sequence_index: int) -> tuple[float, float, float]:
    hx, hy, ht = halton(sequence_index)
    return scale(hx, -8.0, 8.0), scale(hy, 3.0, 17.0), scale(ht, 0.15, 0.35)


def ood_sample(index: int, sequence_index: int) -> tuple[float, float, float]:
    hx, hy, _ = halton(sequence_index)
    side = -1.0 if index % 2 == 0 else 1.0
    # Sources occupy edge bands outside the training x0 interval but remain
    # inside the non-PML output window. Pulse widths are also out of range.
    x0 = side * scale(hx, 8.1, 9.25)
    y0 = scale(hy, 2.5, 17.5)
    duration = 0.12 if (index // 2) % 2 == 0 else 0.40
    return x0, y0, duration


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    fields = (
        "case_id", "split", "file", "design", "sequence_index",
        "x0_km", "y0_km", "T_s", "M0", "t0_s", "tend_s", "iplot",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate_model_inputs(model: str, samples: list[dict[str, object]], template: str) -> None:
    model_root = ROOT / model
    by_directory: dict[str, list[dict[str, object]]] = {
        "train-input": [],
        "test-input": [],
    }

    for directory in by_directory:
        target = model_root / directory
        target.mkdir(parents=True, exist_ok=True)
        for old_input in target.glob("*.in"):
            old_input.unlink()

    for sample in samples:
        directory = str(sample["directory"])
        case_id = str(sample["case_id"])
        filename = f"{case_id}.in"
        prefix = f"{model.lower()}_ps_g_{case_id}"
        settings = {
            "output_prefix": prefix,
            "output_compression": "compressed",
            "tend": "6.0",
            "iplot": "4",
            "x0": f'{sample["x0_km"]:.6f}',
            "y0": f'{sample["y0_km"]:.6f}',
            "T": f'{sample["T_s"]:.6f}',
        }
        (model_root / directory / filename).write_text(
            replace_settings(template, settings), encoding="utf-8")

        by_directory[directory].append({
            "case_id": case_id,
            "split": sample["split"],
            "file": filename,
            "design": sample["design"],
            "sequence_index": sample["sequence_index"],
            "x0_km": f'{sample["x0_km"]:.6f}',
            "y0_km": f'{sample["y0_km"]:.6f}',
            "T_s": f'{sample["T_s"]:.6f}',
            "M0": "0.02824",
            "t0_s": "1.0",
            "tend_s": "6.0",
            "iplot": "4",
        })

    for directory, rows in by_directory.items():
        write_manifest(model_root / directory / "manifest.csv", rows)


def main() -> None:
    template = BASE_INPUT.read_text(encoding="utf-8")
    samples: list[dict[str, object]] = []
    sequence_index = SEED_SKIP

    for split, count, directory, is_ood in SPLITS:
        for local_index in range(count):
            if is_ood:
                x0, y0, duration = ood_sample(local_index, sequence_index)
                design = "edge-and-duration-ood"
            else:
                x0, y0, duration = regular_sample(sequence_index)
                design = "halton-in-distribution"
            samples.append({
                "case_id": f"{split}_{local_index:04d}",
                "split": split,
                "directory": directory,
                "design": design,
                "sequence_index": sequence_index,
                "x0_km": x0,
                "y0_km": y0,
                "T_s": duration,
            })
            sequence_index += 1

    for model in ("FNO", "PINO"):
        generate_model_inputs(model, samples, template)

    print("Generated identical physical designs for FNO and PINO:")
    for split, count, directory, _ in SPLITS:
        print(f"  {split:10s} {count:3d} files per model in {directory}/")


if __name__ == "__main__":
    main()

