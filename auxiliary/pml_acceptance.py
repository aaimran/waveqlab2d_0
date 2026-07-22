#!/usr/bin/env python3
"""Run SAT-vs-PML pulse checks and write acceptance summaries."""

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
import simulation_2d as Sim


def read_key_values(path):
    values = {}
    with open(path) as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if not line or '=' not in line:
                continue
            key, value = [part.strip() for part in line.split('=', 1)]
            values[key] = value
    return values


def write_case_input(base_input, case_path, absorbing_method, output_prefix, overrides):
    values = read_key_values(base_input)
    values.update({
        'output_prefix': f"{output_prefix}_{absorbing_method}",
        'absorbing_method': absorbing_method,
        'output_format': 'npz',
        'output_compression': 'uncompressed',
        'output_streaming': 'false',
        'simulation_type': 'PointSource',
    })
    values.update({key: str(value) for key, value in overrides.items() if value is not None})
    with open(case_path, 'w') as f:
        for key in sorted(values):
            f.write(f"{key} = {values[key]}\n")


def load_output_summary(out_file, late_fraction):
    with np.load(out_file, allow_pickle=True) as data:
        left = data['DomainOutput_l'].astype(np.float64)
        right = data['DomainOutput_r'].astype(np.float64)
        fault = data['FaultOutput'].astype(np.float64)
        snap_energy = np.sum(left * left, axis=(0, 1, 3)) + np.sum(right * right, axis=(0, 1, 3))
        n_late = max(1, int(np.ceil(len(snap_energy) * late_fraction)))
        late = snap_energy[-n_late:]
        metadata = json.loads(str(data['metadata']))
        return {
            'output_file': out_file,
            'run_id': metadata['run_id'],
            'nx': int(metadata['nx']),
            'ny': int(metadata['ny']),
            'nt': int(metadata['nt']),
            'dt': float(metadata['dt']),
            'wall_time_s': float(metadata['wall_time_s']),
            'snap_count': int(len(snap_energy)),
            'peak_energy': float(np.max(snap_energy)),
            'late_mean_energy': float(np.mean(late)),
            'late_max_energy': float(np.max(late)),
            'final_energy': float(snap_energy[-1]),
            'finite_output': bool(
                np.isfinite(left).all()
                and np.isfinite(right).all()
                and np.isfinite(fault).all()
            ),
        }


def pml_aux_memory_mib(params):
    nx_total = int(params.get('nx_left', params['nx'])) + int(
        params.get('nx_right', params['nx']))
    ny = int(params['ny'])
    nf = int(params['nf'])
    aux_per_cell = 2 * nf
    bytes_per_float = 8
    return nx_total * ny * aux_per_cell * bytes_per_float / (1024.0 * 1024.0)


def run_case(base_input, absorbing_method, output_prefix, num_threads, root_dir, overrides, quiet):
    with tempfile.TemporaryDirectory(prefix='waveqlab2d_pml_accept_') as tmp:
        case_input = os.path.join(tmp, f'{absorbing_method}.in')
        write_case_input(base_input, case_input, absorbing_method, output_prefix, overrides)
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(case_input, num_threads, root_dir)
        else:
            out_file = Sim.run_sim(case_input, num_threads, root_dir)
    return out_file


def acceptance_row(sat, pml, params, late_ratio_threshold, final_ratio_threshold,
                   memory_threshold_mib):
    late_ratio = pml['late_mean_energy'] / max(sat['late_mean_energy'], 1.0e-300)
    final_ratio = pml['final_energy'] / max(sat['final_energy'], 1.0e-300)
    memory_mib = pml_aux_memory_mib(params)
    return {
        'base_input': params['_base_input'],
        'fd_type': params['fd_type'],
        'fd_order': int(params['fd_order']),
        'nx': int(params['nx']),
        'ny': int(params['ny']),
        'nt': int(params['nt']),
        'sat_late_mean_energy': sat['late_mean_energy'],
        'pml_late_mean_energy': pml['late_mean_energy'],
        'late_energy_ratio': late_ratio,
        'sat_final_energy': sat['final_energy'],
        'pml_final_energy': pml['final_energy'],
        'final_energy_ratio': final_ratio,
        'late_ratio_threshold': late_ratio_threshold,
        'final_ratio_threshold': final_ratio_threshold,
        'sat_finite': sat['finite_output'],
        'pml_finite': pml['finite_output'],
        'pml_aux_memory_mib': memory_mib,
        'memory_threshold_mib': memory_threshold_mib,
        'needs_slab_optimization': memory_mib > memory_threshold_mib,
        'accepted': (
            sat['finite_output']
            and pml['finite_output']
            and late_ratio <= late_ratio_threshold
            and final_ratio <= final_ratio_threshold
        ),
    }


def write_csv(row, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def write_markdown(row, sat, pml, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    generated = time.strftime('%Y-%m-%d %H:%M:%S')
    verdict = 'PASS' if row['accepted'] else 'REVIEW'
    with open(path, 'w') as f:
        f.write("# PML Acceptance Report\n\n")
        f.write(f"Generated: {generated}\n\n")
        f.write(f"Verdict: **{verdict}**\n\n")
        f.write("| Metric | SAT | PML | Ratio | Threshold |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        f.write(
            f"| Late mean energy | {sat['late_mean_energy']:.6g} | "
            f"{pml['late_mean_energy']:.6g} | {row['late_energy_ratio']:.6g} | "
            f"{row['late_ratio_threshold']:.6g} |\n"
        )
        f.write(
            f"| Final energy | {sat['final_energy']:.6g} | {pml['final_energy']:.6g} | "
            f"{row['final_energy_ratio']:.6g} | {row['final_ratio_threshold']:.6g} |\n"
        )
        f.write("\nPML auxiliary memory:\n\n")
        f.write(
            f"- Full-grid auxiliary storage: {row['pml_aux_memory_mib']:.3f} MiB\n"
        )
        f.write(f"- Slab optimization threshold: {row['memory_threshold_mib']:.3f} MiB\n")
        f.write(f"- Needs slab optimization now: `{row['needs_slab_optimization']}`\n\n")
        f.write("Outputs:\n\n")
        f.write(f"- SAT: `{sat['output_file']}`\n")
        f.write(f"- PML: `{pml['output_file']}`\n\n")
        f.write("Notes:\n\n")
        f.write("- This compares a point-source pulse run with SAT and PML settings.\n")
        f.write("- `REVIEW` means the PML path ran, but the configured acceptance ratios were not met.\n")
        f.write("- Thresholds are configurable and should match the target science use case.\n")


def main(argv=None, root_dir=None):
    if root_dir is None:
        root_dir = ROOT
    parser = argparse.ArgumentParser(description='Run SAT-vs-PML pulse acceptance check.')
    parser.add_argument('base_input')
    parser.add_argument('-np', '--np', type=int, default=1)
    parser.add_argument('--output-prefix', default='pml_acceptance')
    parser.add_argument('--tend')
    parser.add_argument('--dt')
    parser.add_argument('--cfl')
    parser.add_argument('--iplot')
    parser.add_argument('--fd-type')
    parser.add_argument('--fd-order')
    parser.add_argument('--mode')
    parser.add_argument('--fric-law')
    parser.add_argument('--source-type')
    parser.add_argument('--simulation-type')
    parser.add_argument('--m0')
    parser.add_argument('--t0')
    parser.add_argument('--source-duration')
    parser.add_argument('--pml-width')
    parser.add_argument('--pml-reflection-target')
    parser.add_argument('--late-fraction', type=float, default=0.25)
    parser.add_argument('--late-ratio-threshold', type=float, default=1.0)
    parser.add_argument('--final-ratio-threshold', type=float, default=1.0)
    parser.add_argument('--memory-threshold-mib', type=float, default=512.0)
    parser.add_argument(
        '--set', action='append', default=[], metavar='KEY=VALUE',
        help='Additional input override. May be repeated.')
    parser.add_argument('--csv', default=os.path.join(root_dir, 'output', 'pml_acceptance.csv'))
    parser.add_argument('--md', default=os.path.join(root_dir, 'knowledge-base',
                                                    'pml_acceptance_report.md'))
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)

    if not os.path.isfile(args.base_input):
        print(f"ERROR: input file not found: {args.base_input}")
        return 1

    overrides = {
        'tend': args.tend,
        'dt': args.dt,
        'cfl': args.cfl,
        'iplot': args.iplot,
        'fd_type': args.fd_type,
        'fd_order': args.fd_order,
        'order': args.fd_order,
        'mode': args.mode,
        'fric_law': args.fric_law,
        'source_type': args.source_type,
        'simulation_type': args.simulation_type,
        'M0': args.m0,
        't0': args.t0,
        'T': args.source_duration,
        'pml_width': args.pml_width,
        'pml_reflection_target': args.pml_reflection_target,
    }
    for item in args.set:
        if '=' not in item:
            parser.error("--set entries must look like KEY=VALUE")
        key, value = [part.strip() for part in item.split('=', 1)]
        overrides[key] = value

    sat_file = run_case(args.base_input, 'sat', args.output_prefix, args.np,
                        root_dir, overrides, args.quiet)
    pml_file = run_case(args.base_input, 'pml', args.output_prefix, args.np,
                        root_dir, overrides, args.quiet)

    sat = load_output_summary(sat_file, args.late_fraction)
    pml = load_output_summary(pml_file, args.late_fraction)
    user = C.parse_infile(args.base_input)
    user.update({key: value for key, value in overrides.items() if value is not None})
    user['absorbing_method'] = 'pml'
    params = C.build_params(user, args.np)
    params['_base_input'] = args.base_input
    row = acceptance_row(
        sat, pml, params, args.late_ratio_threshold, args.final_ratio_threshold,
        args.memory_threshold_mib)
    write_csv(row, args.csv)
    write_markdown(row, sat, pml, args.md)

    print(f"Wrote CSV: {args.csv}")
    print(f"Wrote report: {args.md}")
    return 0 if row['accepted'] else 2


if __name__ == '__main__':
    sys.exit(main())
