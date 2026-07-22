#!/usr/bin/env python3
"""
Wavefield snapshot grid generator for WaveQLab 2D
=================================================

Usage:
    python3 wavefield_snapshots.py -i fname.npz -n 5
    python3 wavefield_snapshots.py -i fname.h5 -n 5 -o snapshots/
    python3 wavefield_snapshots.py -i fname.npz -n 1.0,2.0,3.0,5.0,6.0

The -n value can be either:
    - an integer count of interior snapshots excluding the first and last time
        samples, so the total number of snapshots saved is n + 2, or
    - a comma-separated list of exact snapshot times, in seconds.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from output_loader import load_metadata, load_output


def _select_snapshot_indices(total_count, interior_count):
    """Return first, evenly spaced interior indices, and last."""
    if total_count <= 0:
        return []
    if total_count <= interior_count + 2:
        return list(range(total_count))

    interior_count = max(0, int(interior_count))
    interior = np.linspace(1, total_count - 2, interior_count)
    interior = np.unique(np.rint(interior).astype(int)).tolist()

    picked = [0]
    for idx in interior:
        if 0 < idx < total_count - 1 and idx not in picked:
            picked.append(idx)
    if picked[-1] != total_count - 1:
        picked.append(total_count - 1)

    if len(picked) < interior_count + 2:
        for idx in range(1, total_count - 1):
            if idx not in picked:
                picked.insert(-1, idx)
            if len(picked) >= interior_count + 2:
                break

    return picked


def _select_snapshot_indices_by_time(snap_times, requested_times):
    """Return snapshot indices nearest to the requested times."""
    snap_times = np.asarray(snap_times, dtype=float)
    selected = []
    used = set()

    for requested in requested_times:
        requested = float(requested)
        idx = int(np.argmin(np.abs(snap_times - requested)))
        if idx not in used:
            selected.append(idx)
            used.add(idx)

    return sorted(selected)


def _stitch_fields(DO_l, DO_r, idx, fi_idx):
    """Stitch left and right domains, skipping the duplicated x = 0 column."""
    p_l = DO_l[:, :, idx, fi_idx].T
    p_r = DO_r[1:, :, idx, fi_idx].T
    return np.hstack([p_l, p_r])


def _time_tag(time_value):
    """Format a snapshot time for use in filenames."""
    return f"t{float(time_value):.2f}s".replace('.', 'p')


def main():
    parser = argparse.ArgumentParser(description='Generate a grid of stitched wavefield snapshots from a 2D simulation .npz or .h5 file.')
    parser.add_argument('-i', '--input', required=True, help='Path to the input .npz or .h5 file')
    parser.add_argument('-n', '--snapshots', default='4',
                        help='Either an integer number of interior snapshots to show, excluding the first and last time samples, or a comma-separated list of exact snapshot times in seconds. Default: 4')
    parser.add_argument('-o', '--output', default='snapshots',
                        help='Output directory for the PNG. Default: snapshots')
    parser.add_argument('--vmax', type=float, default=None,
                        help='Optional color scale limit. Auto-scaled if not specified.')
    parser.add_argument('--dpi', type=int, default=150, help='DPI of the output PNG. Default: 150')

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f'ERROR: input file not found: {args.input}', file=sys.stderr)
        sys.exit(1)

    print(f'Loading simulation data: {args.input}')
    try:
        data = load_output(args.input)
        meta = load_metadata(data)
    except Exception as exc:
        print(f'ERROR: failed to load or parse input file: {exc}', file=sys.stderr)
        sys.exit(1)

    DO_l = data['DomainOutput_l']
    DO_r = data['DomainOutput_r']
    snap_times = data['snap_times']
    x_l = data['x_l']
    x_r = data['x_r']
    Ly = float(meta['Ly'])
    mode = meta.get('mode', 'II')
    unit_str = 'km/s' if meta.get('simulation_type', '').upper() == 'POINTSOURCE' else 'm/s'

    fi_idx = 1 if mode == 'II' else 0
    comp_name = 'vy' if mode == 'II' else 'vz'

    x_stitched = np.concatenate([x_l, x_r[1:]])
    x_extent = [float(x_stitched[0]), float(x_stitched[-1])]

    total_snapshots = DO_l.shape[2]

    selected = []
    selected_label = None
    requested_times = None
    try:
        interior_count = int(str(args.snapshots).strip())
        selected = _select_snapshot_indices(total_snapshots, interior_count)
        selected_label = interior_count
        if len(selected) < interior_count + 2:
            print(f'WARNING: only {len(selected)} snapshots available; requested {interior_count + 2}. Showing all available snapshots.', file=sys.stderr)
    except ValueError:
        requested_times = [float(part.strip()) for part in str(args.snapshots).split(',') if part.strip()]
        if not requested_times:
            print('ERROR: -n must be either an integer or a comma-separated list of times.', file=sys.stderr)
            sys.exit(1)
        selected = _select_snapshot_indices_by_time(snap_times, requested_times)
        selected_label = ','.join(f'{time_value:g}' for time_value in requested_times)

    if not selected:
        print('ERROR: no snapshots available in the input file.', file=sys.stderr)
        sys.exit(1)

    if requested_times is not None and len(selected) < len(requested_times):
        print(f'WARNING: some requested times mapped to duplicate snapshots; saving {len(selected)} unique snapshots.', file=sys.stderr)

    vmax = args.vmax
    if vmax is None:
        val_max = max(
            np.abs(DO_l[:, :, selected, fi_idx]).max(),
            np.abs(DO_r[:, :, selected, fi_idx]).max(),
            1e-10,
        )
        vmax = float(val_max) * 1.1

    out_dir = args.output or 'snapshots'
    os.makedirs(out_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(args.input))[0]

    for idx in selected:
        fig, ax = plt.subplots(figsize=(8, 5))
        img = _stitch_fields(DO_l, DO_r, idx, fi_idx)
        im = ax.imshow(img, aspect='auto', extent=[x_extent[0], x_extent[1], Ly, 0],
                       cmap='seismic', vmin=-vmax, vmax=vmax, interpolation='bilinear')
        ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
        ax.set_title(f'Domain snapshot | t = {float(snap_times[idx]):.2f} s')
        ax.set_xlabel('x [km]')
        ax.set_ylabel('y [km]')
        fig.colorbar(im, ax=ax, label=f'{comp_name} [{unit_str}]')
        fig.suptitle(
            f'Domain snapshots | fric={meta["fric_law"]} | run={meta.get("run_id", "unknown")}',
            y=0.98,
        )
        fig.tight_layout()

        out_path = os.path.join(out_dir, f'{basename}_{_time_tag(snap_times[idx])}.png')
        fig.savefig(out_path, dpi=args.dpi, bbox_inches='tight')
        print(f'Saved: {out_path}')
        plt.close(fig)


if __name__ == '__main__':
    main()
