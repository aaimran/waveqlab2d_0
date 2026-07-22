#!/usr/bin/env python3
"""Generate the shared FNO/PINO simulation dataset, restart safely."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "venv" / "bin" / "python"
SOLVER = ROOT / "waveqlab2d.py"
STAGING = ROOT / "output"
STATUS_FILE = ROOT / "FNO" / "dataset-generation.jsonl"


def parse_input(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def valid_archive(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return False
    try:
        with np.load(path, allow_pickle=True) as data:
            required = {"DomainOutput_l", "DomainOutput_r", "snap_times", "metadata"}
            if not required.issubset(data.files):
                return False
            left = data["DomainOutput_l"]
            right = data["DomainOutput_r"]
            return left.ndim == 4 and right.ndim == 4 and left.shape[-1] == 5
    except Exception:
        return False


def wait_for_valid_archive(path: Path, timeout_s: float = 30.0) -> bool:
    """Allow cloud-backed/external filesystems to publish a completed write."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if valid_archive(path):
            return True
        time.sleep(1.0)
    return valid_archive(path)


def find_valid(directory: Path, prefix: str) -> Path | None:
    for path in sorted(directory.glob(f"{prefix}_*.npz"), reverse=True):
        if valid_archive(path):
            return path
    return None


def wait_for_generated(directory: Path, prefix: str, timeout_s: float = 30.0) -> Path | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        path = find_valid(directory, prefix)
        if path is not None:
            return path
        time.sleep(1.0)
    return find_valid(directory, prefix)


def replace_symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() == target.resolve():
            return
        link.unlink()
    elif link.exists():
        raise RuntimeError(f"refusing to replace non-symlink PINO output: {link}")
    link.symlink_to(Path(os.path.relpath(target, link.parent)))


def record(**entry: object) -> None:
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with STATUS_FILE.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")


def cases() -> list[tuple[str, dict[str, str]]]:
    result = []
    for input_group, output_group in (
        ("train-input", "train-output"),
        ("test-input", "test-output"),
    ):
        manifest = ROOT / "FNO" / input_group / "manifest.csv"
        with manifest.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                result.append((output_group, row))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fno-only", action="store_true",
                        help="Generate FNO archives without creating PINO links")
    args = parser.parse_args()

    queue = cases()
    if args.limit is not None:
        queue = queue[: args.limit]

    completed = 0
    skipped = 0
    failed = 0

    for position, (output_group, row) in enumerate(queue, start=1):
        case_id = row["case_id"]
        input_path = ROOT / "FNO" / output_group.replace("output", "input") / row["file"]
        settings = parse_input(input_path)
        prefix = settings["output_prefix"]
        fno_directory = ROOT / "FNO" / output_group
        pino_directory = ROOT / "PINO" / output_group
        fno_directory.mkdir(parents=True, exist_ok=True)

        fno_output = find_valid(fno_directory, prefix)
        if fno_output is not None:
            suffix = fno_output.name.removeprefix(prefix)
            pino_output = pino_directory / f"pino_ps_g_{case_id}{suffix}"
            if not args.fno_only:
                replace_symlink(pino_output, fno_output)
            skipped += 1
            print(f"[{position:03d}/{len(queue):03d}] SKIP {case_id}", flush=True)
            continue

        staged = find_valid(STAGING, prefix)
        if staged is not None:
            fno_output = fno_directory / staged.name
            shutil.move(staged, fno_output)
            suffix = fno_output.name.removeprefix(prefix)
            pino_output = pino_directory / f"pino_ps_g_{case_id}{suffix}"
            if not args.fno_only:
                replace_symlink(pino_output, fno_output)
            completed += 1
            record(case_id=case_id, split=row["split"], status="recovered",
                   output=str(fno_output), bytes=fno_output.stat().st_size)
            print(f"[{position:03d}/{len(queue):03d}] RECOVER {case_id}", flush=True)
            continue

        free_bytes = shutil.disk_usage(ROOT).free
        if free_bytes < 20 * 1024**3:
            record(case_id=case_id, status="stopped-low-disk", free_bytes=free_bytes)
            print("Stopping: less than 20 GiB free", file=sys.stderr, flush=True)
            return 2

        print(f"[{position:03d}/{len(queue):03d}] RUN {case_id}", flush=True)
        started = time.monotonic()
        process = subprocess.run(
            [str(PYTHON), str(SOLVER), str(input_path), "-np", str(args.threads)],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        elapsed = time.monotonic() - started
        staged = wait_for_generated(STAGING, prefix) if process.returncode == 0 else None
        if process.returncode != 0 or staged is None:
            failed += 1
            record(case_id=case_id, split=row["split"], status="failed",
                   returncode=process.returncode, elapsed_s=elapsed,
                   stderr=process.stderr[-4000:])
            print(f"[{position:03d}/{len(queue):03d}] FAIL {case_id}", flush=True)
            continue

        fno_output = fno_directory / staged.name
        shutil.move(staged, fno_output)
        suffix = fno_output.name.removeprefix(prefix)
        pino_output = pino_directory / f"pino_ps_g_{case_id}{suffix}"
        timing_candidates = sorted((STAGING / "timing").glob(f"{prefix}_*_timing.npz"))
        if timing_candidates:
            timing_source = timing_candidates[-1]
            timing_target = fno_output.parent / "timing" / timing_source.name
            timing_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(timing_source, timing_target)

        if not args.fno_only:
            replace_symlink(pino_output, fno_output)
        completed += 1
        record(case_id=case_id, split=row["split"], status="complete",
               elapsed_s=elapsed, output=str(fno_output), bytes=fno_output.stat().st_size)
        print(
            f"[{position:03d}/{len(queue):03d}] DONE {case_id} "
            f"({elapsed:.1f}s, {fno_output.stat().st_size / 1024**2:.1f} MiB)",
            flush=True,
        )

    record(status="batch-complete", completed=completed, skipped=skipped, failed=failed)
    print(f"Batch complete: completed={completed} skipped={skipped} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
