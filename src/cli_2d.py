"""Command-line interface for WaveQLab 2D."""

import argparse
import contextlib
import os
import sys

import numba

import simulation_2d as Sim


class TeeStream:
    """Write stream output to multiple targets."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main(argv=None, root_dir=None):
    """Run the WaveQLab 2D command-line interface."""
    if root_dir is None:
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser(
        description='2D dynamic rupture simulation (SBP-SAT, RK4, Numba)')
    parser.add_argument('infile', help='Path to .in parameter file')
    parser.add_argument('-np', '--np', type=int, default=numba.config.NUMBA_NUM_THREADS,
                        help='Number of Numba threads (default: all available)')
    parser.add_argument(
        '--backend', choices=('cpu', 'cuda', 'mps', 'auto'),
        help='Override compute_backend from the input file')
    parser.add_argument(
        '--precision', choices=('float64', 'float32'),
        help='Override precision from the input file')
    parser.add_argument(
        '--device', help='Override gpu_device with auto or a zero-based index')
    args = parser.parse_args(argv)

    if not os.path.isfile(args.infile):
        print(f"ERROR: input file not found: {args.infile}")
        return 1

    log_dir = os.path.join(root_dir, 'log')
    os.makedirs(log_dir, exist_ok=True)
    log_name = f"{os.path.splitext(os.path.basename(args.infile))[0]}.log"
    log_path = os.path.join(log_dir, log_name)

    with open(log_path, 'w', buffering=1) as log_file:
        tee_out = TeeStream(sys.stdout, log_file)
        tee_err = TeeStream(sys.stderr, log_file)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            print(f"Logging console output to: {log_path}")
            Sim.run_sim(
                args.infile, args.np, root_dir,
                backend=args.backend, precision=args.precision, gpu_device=args.device)

    return 0
