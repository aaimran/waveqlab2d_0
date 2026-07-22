#!/usr/bin/env python3
"""Benchmark enabled finite-difference families from one base input file."""

import argparse
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import config_2d as C
import fd_2d as FD
import simulation_2d as Sim


def parse_case(text):
    """Parse a case string like `central:6`."""
    if ':' not in text:
        raise argparse.ArgumentTypeError("case must look like fd_type:fd_order")
    fd_type, order = text.split(':', 1)
    fd_type = fd_type.strip().lower()
    try:
        fd_order = int(order)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("fd_order must be an integer") from exc
    if fd_type not in FD.IMPLEMENTED_FD_TYPES:
        raise argparse.ArgumentTypeError(
            f"fd_type must be one of {FD.IMPLEMENTED_FD_TYPES}")
    if fd_order not in FD.implemented_orders(fd_type):
        raise argparse.ArgumentTypeError(
            f"fd_order for {fd_type} must be one of {FD.implemented_orders(fd_type)}")
    return fd_type, fd_order


def default_cases():
    """Return a compact default benchmark matrix."""
    return [
        (FD.FD_CENTRAL, 6),
        (FD.FD_UPWIND, 6),
        (FD.FD_UPWIND_DRP, 6),
    ]


def case_label(fd_type, fd_order):
    """Return a filesystem-safe benchmark case label."""
    return f"{fd_type}_o{fd_order}"


def read_key_values(path):
    """Read a WaveQLab key=value input while preserving unknown values as text."""
    values = {}
    with open(path) as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if not line or '=' not in line:
                continue
            key, value = [part.strip() for part in line.split('=', 1)]
            values[key] = value
    return values


def write_case_input(base_input, case_path, fd_type, fd_order, overrides):
    """Write one benchmark input derived from a base input file."""
    values = read_key_values(base_input)
    prefix = overrides.get('output_prefix') or values.get('output_prefix', 'stencil_benchmark')
    values.update({
        'output_prefix': f"{prefix}_{case_label(fd_type, fd_order)}",
        'fd_type': fd_type,
        'sbp_family': FD.SBP_DIAGONAL,
        'fd_order': str(fd_order),
        'order': str(fd_order),
        'output_timing': 'true',
    })
    values.update({
        key: str(value)
        for key, value in overrides.items()
        if value is not None and key != 'output_prefix'
    })

    with open(case_path, 'w') as f:
        for key in sorted(values):
            f.write(f"{key} = {values[key]}\n")


def timing_path_for_output(out_file):
    """Return the timing archive path associated with an output archive path."""
    stem = os.path.splitext(os.path.basename(out_file))[0]
    return os.path.join(os.path.dirname(out_file), 'timing', f"{stem}_timing.npz")


def load_timing_summary(timing_file):
    """Load one timing archive and return metadata plus timing arrays."""
    with np.load(timing_file, allow_pickle=True) as data:
        metadata = json.loads(str(data['metadata']))
        compute = data['step_time_compute']
        total = data['step_time_total']
        overhead = data['step_time_overhead']
        return {
            'run_id': metadata['run_id'],
            'output_prefix': metadata['output_prefix'],
            'nx': int(metadata['nx']),
            'ny': int(metadata['ny']),
            'nt': int(metadata['nt']),
            'dt': float(metadata['dt']),
            'wall_time_s': float(metadata['wall_time_s']),
            'mean_step_compute_ms': float(compute.mean() * 1e3),
            'median_step_compute_ms': float(np.median(compute) * 1e3),
            'max_step_compute_ms': float(compute.max() * 1e3),
            'mean_step_total_ms': float(total.mean() * 1e3),
            'mean_step_overhead_ms': float(overhead.mean() * 1e3),
            'numba_threads': int(metadata['numba_threads']),
        }


def run_case(base_input, fd_type, fd_order, num_threads, root_dir, overrides, quiet):
    """Run one benchmark case and return a summary row."""
    with tempfile.TemporaryDirectory(prefix='waveqlab2d_stencil_') as tmp:
        case_input = os.path.join(tmp, f"{case_label(fd_type, fd_order)}.in")
        write_case_input(base_input, case_input, fd_type, fd_order, overrides)
        user = C.parse_infile(case_input)
        params = C.build_params(user, num_threads)
        C.validate(params)

        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(case_input, num_threads, root_dir)
        else:
            out_file = Sim.run_sim(case_input, num_threads, root_dir)

    timing_file = timing_path_for_output(out_file)
    row = load_timing_summary(timing_file)
    row.update({
        'fd_type': fd_type,
        'fd_order': fd_order,
        'absorbing_method': params['absorbing_method'],
        'output_file': out_file,
        'timing_file': timing_file,
    })
    return row


def write_csv(rows, path):
    """Write benchmark rows to CSV."""
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        'fd_type',
        'fd_order',
        'absorbing_method',
        'run_id',
        'nx',
        'ny',
        'nt',
        'dt',
        'wall_time_s',
        'mean_step_compute_ms',
        'median_step_compute_ms',
        'max_step_compute_ms',
        'mean_step_total_ms',
        'mean_step_overhead_ms',
        'numba_threads',
        'output_file',
        'timing_file',
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, '') for name in fieldnames})


def write_markdown(rows, path, base_input):
    """Write a compact benchmark report."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(path, 'w') as f:
        f.write("# Stencil Benchmark Report\n\n")
        f.write(f"Generated: {now}\n\n")
        f.write(f"Base input: `{base_input}`\n\n")
        f.write(
            "| FD type | Order | Absorber | Grid | nt | Wall s | "
            "Mean compute ms | Mean total ms | Threads |\n"
        )
        f.write("|---|---:|---|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| {row['fd_type']} | {row['fd_order']} | {row['absorbing_method']} | "
                f"{row['nx']}x{row['ny']} | {row['nt']} | "
                f"{row['wall_time_s']:.6g} | {row['mean_step_compute_ms']:.6g} | "
                f"{row['mean_step_total_ms']:.6g} | {row['numba_threads']} |\n"
            )
        f.write("\nNotes:\n\n")
        f.write("- Use identical physics/grid settings when comparing stencils.\n")
        f.write("- First-run timings may include filesystem and cache effects.\n")
        f.write("- Use `--absorbing-method pml` for PML timing smoke checks.\n")


def parse_overrides(args):
    """Build input overrides from CLI args."""
    return {
        'output_prefix': args.output_prefix,
        'tend': args.tend,
        'dt': args.dt,
        'cfl': args.cfl,
        'iplot': args.iplot,
        'absorbing_method': args.absorbing_method,
        'pml_width': args.pml_width,
        'pml_profile_order': args.pml_profile_order,
        'pml_reflection_target': args.pml_reflection_target,
        'pml_max_damping': args.pml_max_damping,
        'pml_apply_x': args.pml_apply_x,
        'pml_apply_y_bottom': args.pml_apply_y_bottom,
        'pml_apply_y_top': args.pml_apply_y_top,
        'output_format': args.output_format,
        'output_compression': args.output_compression,
        'output_streaming': args.output_streaming,
    }


def main(argv=None, root_dir=None):
    """Run stencil benchmark cases."""
    if root_dir is None:
        root_dir = ROOT

    parser = argparse.ArgumentParser(
        description='Run comparable stencil benchmarks.')
    parser.add_argument('base_input', help='Base .in file to clone for each benchmark case')
    parser.add_argument(
        '--case', action='append', type=parse_case,
        help='Benchmark case as fd_type:fd_order. Repeat for multiple cases.')
    parser.add_argument('-np', '--np', type=int, default=1, help='Numba threads')
    parser.add_argument('--tend', help='Override tend')
    parser.add_argument('--dt', help='Override dt')
    parser.add_argument('--cfl', help='Override cfl')
    parser.add_argument('--iplot', help='Override iplot')
    parser.add_argument('--absorbing-method', choices=('sat', 'pml'), default='sat')
    parser.add_argument('--pml-width', help='Override pml_width')
    parser.add_argument('--pml-profile-order', help='Override pml_profile_order')
    parser.add_argument('--pml-reflection-target', help='Override pml_reflection_target')
    parser.add_argument('--pml-max-damping', help='Override pml_max_damping')
    parser.add_argument('--pml-apply-x', choices=('true', 'false'), help='Override pml_apply_x')
    parser.add_argument('--pml-apply-y-bottom', choices=('true', 'false'),
                        help='Override pml_apply_y_bottom')
    parser.add_argument('--pml-apply-y-top', choices=('true', 'false'),
                        help='Override pml_apply_y_top')
    parser.add_argument('--output-prefix', default='stencil_benchmark')
    parser.add_argument('--output-format', choices=('npz', 'hdf5'), default='npz')
    parser.add_argument('--output-compression', choices=('compressed', 'uncompressed'),
                        default='uncompressed')
    parser.add_argument('--output-streaming', choices=('true', 'false'), default='false')
    parser.add_argument('--csv', default=os.path.join(root_dir, 'output', 'stencil_benchmark.csv'))
    parser.add_argument('--md', default=os.path.join(root_dir, 'knowledge-base',
                                                    'stencil_benchmark_report.md'))
    parser.add_argument('--quiet', action='store_true', help='Suppress per-step simulation output')
    args = parser.parse_args(argv)

    if not os.path.isfile(args.base_input):
        print(f"ERROR: input file not found: {args.base_input}")
        return 1

    cases = args.case or default_cases()
    overrides = parse_overrides(args)
    rows = [
        run_case(args.base_input, fd_type, fd_order, args.np, root_dir, overrides, args.quiet)
        for fd_type, fd_order in cases
    ]
    write_csv(rows, args.csv)
    write_markdown(rows, args.md, args.base_input)

    print(f"Wrote CSV: {args.csv}")
    print(f"Wrote report: {args.md}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
