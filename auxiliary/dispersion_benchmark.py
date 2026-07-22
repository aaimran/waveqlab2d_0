#!/usr/bin/env python3
"""Interior-stencil dispersion summaries for WaveQLab 2D FD families."""

import argparse
import csv
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import fd_2d as FD
from kernels.sbp_upwind_coefficients import COEFFICIENTS as UPWIND_COEFFICIENTS
from kernels.sbp_upwind_drp_coefficients import COEFFICIENTS as DRP_COEFFICIENTS


CENTRAL_COEFFICIENTS = {
    2: {1: 0.5, -1: -0.5},
    4: {2: -1.0 / 12.0, 1: 2.0 / 3.0, -1: -2.0 / 3.0, -2: 1.0 / 12.0},
    6: {
        3: 1.0 / 60.0,
        2: -3.0 / 20.0,
        1: 3.0 / 4.0,
        -1: -3.0 / 4.0,
        -2: 3.0 / 20.0,
        -3: -1.0 / 60.0,
    },
}


def _upwind_symbol_coefficients(source, order, side):
    data = source[order]
    coeffs = {0: data[f'central_{side}']}
    for idx, value in enumerate(data[f'lower_{side}'], start=1):
        coeffs[-idx] = value
    for idx, value in enumerate(data[f'upper_{side}'], start=1):
        coeffs[idx] = value
    return coeffs


def _symbol(coeffs, theta):
    value = 0.0j
    for offset, coeff in coeffs.items():
        value += coeff * np.exp(1j * offset * theta)
    return value


def _family_symbol(fd_type, order, theta):
    if fd_type == FD.FD_CENTRAL:
        plus = _symbol(CENTRAL_COEFFICIENTS[order], theta)
        return plus, plus
    source = UPWIND_COEFFICIENTS if fd_type == FD.FD_UPWIND else DRP_COEFFICIENTS
    plus = _symbol(_upwind_symbol_coefficients(source, order, 'plus'), theta)
    minus = _symbol(_upwind_symbol_coefficients(source, order, 'minus'), theta)
    central = 0.5 * (plus + minus)
    dissipative = 0.5 * (plus - minus)
    return central, dissipative


def _metrics(fd_type, order, theta_max, samples):
    thetas = np.linspace(1.0e-8, theta_max, samples)
    phase_errors = []
    dissipation = []
    for theta in thetas:
        central, dissipative = _family_symbol(fd_type, order, theta)
        k_eff = central.imag
        phase_errors.append(abs(k_eff / theta - 1.0))
        dissipation.append(max(0.0, -dissipative.real))
    return {
        'fd_type': fd_type,
        'fd_order': order,
        'theta_max': theta_max,
        'samples': samples,
        'max_phase_error': float(np.max(phase_errors)),
        'mean_phase_error': float(np.mean(phase_errors)),
        'max_dissipation_symbol': float(np.max(dissipation)),
        'mean_dissipation_symbol': float(np.mean(dissipation)),
    }


def default_cases():
    cases = []
    for fd_type in FD.IMPLEMENTED_FD_TYPES:
        for order in FD.implemented_orders(fd_type):
            cases.append((fd_type, order))
    return cases


def parse_case(text):
    if ':' not in text:
        raise argparse.ArgumentTypeError("case must look like fd_type:fd_order")
    fd_type, order = text.split(':', 1)
    fd_type = fd_type.strip().lower()
    try:
        order = int(order)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("fd_order must be an integer") from exc
    if fd_type not in FD.IMPLEMENTED_FD_TYPES:
        raise argparse.ArgumentTypeError(
            f"fd_type must be one of {FD.IMPLEMENTED_FD_TYPES}")
    if order not in FD.implemented_orders(fd_type):
        raise argparse.ArgumentTypeError(
            f"fd_order for {fd_type} must be one of {FD.implemented_orders(fd_type)}")
    return fd_type, order


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        'fd_type',
        'fd_order',
        'theta_max',
        'samples',
        'max_phase_error',
        'mean_phase_error',
        'max_dissipation_symbol',
        'mean_dissipation_symbol',
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write("# Dispersion Benchmark Report\n\n")
        f.write(
            "Interior-stencil modified-wavenumber summary. Phase error is "
            "`abs(k_eff / k - 1)` over the sampled band.\n\n"
        )
        f.write(
            "| FD type | Order | theta max | Max phase error | Mean phase error | "
            "Max dissipation symbol |\n"
        )
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| {row['fd_type']} | {row['fd_order']} | {row['theta_max']:.6g} | "
                f"{row['max_phase_error']:.6g} | {row['mean_phase_error']:.6g} | "
                f"{row['max_dissipation_symbol']:.6g} |\n"
            )
        f.write("\nNotes:\n\n")
        f.write("- This report uses interior symbols only; boundary/SAT effects are not included.\n")
        f.write("- Upwind families report the paired central part for phase and the D+/D- split for dissipation.\n")


def main(argv=None, root_dir=None):
    if root_dir is None:
        root_dir = ROOT
    parser = argparse.ArgumentParser(description='Compute interior-stencil dispersion metrics.')
    parser.add_argument('--case', action='append', type=parse_case)
    parser.add_argument('--theta-max', type=float, default=0.8 * math.pi)
    parser.add_argument('--samples', type=int, default=512)
    parser.add_argument('--csv', default=os.path.join(root_dir, 'output', 'dispersion_benchmark.csv'))
    parser.add_argument('--md', default=os.path.join(root_dir, 'knowledge-base',
                                                    'dispersion_benchmark_report.md'))
    args = parser.parse_args(argv)

    cases = args.case or default_cases()
    rows = [_metrics(fd_type, order, args.theta_max, args.samples) for fd_type, order in cases]
    write_csv(rows, args.csv)
    write_markdown(rows, args.md)
    print(f"Wrote CSV: {args.csv}")
    print(f"Wrote report: {args.md}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
