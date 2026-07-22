#!/usr/bin/env python3
# ruff: noqa: E402, I001
"""
Compare multiple WaveQLab 2D datasets against one reference, plotting only diffs.

Usage:
    python3 auxiliary/wavefield_comapre_2.py --ref output/ref.npz -i output/a.npz output/b.npz
    python3 auxiliary/wavefield_comapre_2.py --ref output/ref.npz -i output/a.npz output/b.npz -p vx
    python3 auxiliary/wavefield_comapre_2.py --ref output/ref.npz -i output/a.npz output/b.npz --xlim -2 2 --ylim 0 8

Defaults:
    -f mp4
    -p vxvy

For -p vxvy, rows are vx and vy; columns are Diff1, Diff2, ...
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from wavefield_compare import (
    _as_float_array,
    _component_index,
    _component_list,
    _default_labels,
    _dynamic_vmax,
    _format_title,
    _load_dataset,
    _make_stitcher,
    _reference_on_target_grid,
    _save_animation_or_figure,
    _select_frames,
    _stitched_x,
    _validate_datasets,
    _y_grid,
)


def _build_multi_datasets(args):
    ref_label = args.ref_label or os.path.splitext(os.path.basename(args.ref))[0]
    target_labels = args.labels or _default_labels(args.input)
    datasets = [_load_dataset(args.ref, ref_label)]
    datasets.extend(_load_dataset(path, label) for path, label in zip(args.input, target_labels, strict=True))
    return datasets


def _dataset_extent(dataset):
    x = _stitched_x(dataset.data)
    y = _y_grid(dataset)
    return [float(x[0]), float(x[-1]), float(y[-1]), float(y[0])]


def _output_path(args, component):
    if args.output:
        base, ext = os.path.splitext(args.output)
        if ext.lower() in ('.mp4', '.gif', '.png'):
            if component == 'vxvy':
                return args.output
            return f"{base}_{component}{ext}"
        if component == 'vxvy':
            return f"{args.output}.{args.format}"
        return f"{args.output}_{component}.{args.format}"

    os.makedirs('comparison', exist_ok=True)
    return os.path.join('comparison', f"compare_multi_{component}_diff.{args.format}")


def _set_view(ax, args):
    ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
    ax.set_xlabel('x [km]')
    ax.set_ylabel('y [km]')
    if args.xlim is not None:
        ax.set_xlim(args.xlim[0], args.xlim[1])
    if args.ylim is not None:
        ax.set_ylim(args.ylim[1], args.ylim[0])


def _diff_frame(stitchers, datasets, target_idx, fi_idx, frame_idx):
    ref = stitchers[0](frame_idx, fi_idx).copy()
    target = stitchers[target_idx](frame_idx, fi_idx)
    return target - _reference_on_target_grid(ref, datasets[0], datasets[target_idx])


def _initial_diff_vmax(diff, dataset, args):
    if args.diff_vmax is not None:
        return float(args.diff_vmax)
    return _dynamic_vmax(diff, dataset, args.xlim, args.ylim)


def _render_diff_grid(datasets, components, frames, args):
    snap_times = _as_float_array(datasets[0].data, 'snap_times')
    stitchers = [_make_stitcher(ds.data['DomainOutput_l'], ds.data['DomainOutput_r']) for ds in datasets]
    n_targets = len(datasets) - 1

    if components == ['vxvy']:
        render_components = ['vx', 'vy']
    else:
        render_components = components

    fig, axes = plt.subplots(
        len(render_components),
        n_targets,
        figsize=(4.8 * n_targets, 4.2 * len(render_components)),
        squeeze=False,
    )

    panels = []
    for row, component in enumerate(render_components):
        fi_idx = _component_index(component)
        for col, target_idx in enumerate(range(1, len(datasets))):
            dataset = datasets[target_idx]
            diff = _diff_frame(stitchers, datasets, target_idx, fi_idx, frames[0])
            vmax = _initial_diff_vmax(diff, dataset, args)
            ax = axes[row, col]
            im = ax.imshow(
                diff,
                aspect='auto',
                extent=_dataset_extent(dataset),
                cmap='seismic',
                vmin=-vmax,
                vmax=vmax,
                interpolation=args.interpolation,
            )
            ax.set_title(f'Diff{target_idx}')
            if n_targets == 1:
                ax.set_title('Diff')
            _set_view(ax, args)
            fig.colorbar(im, ax=ax, label=f'delta {component}')
            panels.append((im, target_idx, fi_idx, dataset))

    title = fig.suptitle(
        _format_title(
            args.title,
            f"Wavefield diff | reference={datasets[0].label}",
            snap_times[frames[0]],
        ),
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    def _update(frame_idx):
        artists = [title]
        for im, target_idx, fi_idx, dataset in panels:
            diff = _diff_frame(stitchers, datasets, target_idx, fi_idx, frame_idx)
            im.set_data(diff)
            if args.diff_vmax is None:
                vmax = _dynamic_vmax(diff, dataset, args.xlim, args.ylim)
                im.set_clim(-vmax, vmax)
            artists.append(im)
        title.set_text(_format_title(
            args.title,
            f"Wavefield diff | reference={datasets[0].label}",
            snap_times[frame_idx],
        ))
        return artists

    ani = animation.FuncAnimation(fig, _update, frames=frames, blit=False)
    component_tag = 'vxvy' if components == ['vxvy'] else '_'.join(components)
    out_path = _output_path(args, component_tag)
    print(f"Rendering diff grid: {out_path}")
    _save_animation_or_figure(fig, ani, out_path, args)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Compare one or more WaveQLab 2D outputs against a reference, plotting differences only.',
        epilog=(
            "Examples:\n"
            "  Default vx/vy diff grid:\n"
            "    python3 auxiliary/wavefield_comapre_2.py --ref output/ref.npz -i output/a.npz output/b.npz\n"
            "  vx only:\n"
            "    python3 auxiliary/wavefield_comapre_2.py --ref output/ref.npz -i output/a.npz output/b.npz -p vx\n"
            "  viewport/subdomain:\n"
            "    python3 auxiliary/wavefield_comapre_2.py --ref output/ref.npz -i output/a.npz output/b.npz --xlim -2 2 --ylim 0 8\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--ref', required=True, help='Reference .npz/.h5/.hdf5 file')
    parser.add_argument('-i', '--input', nargs='+', required=True,
                        help='One or more target output files to subtract from the reference')
    parser.add_argument('--ref-label', default=None, help='Optional label for --ref. Default: reference file basename')
    parser.add_argument('-title', '--title', default=None,
                        help='Optional figure title. Use <Time> for the live timestamp; if omitted, time is appended automatically.')
    parser.add_argument('--labels', nargs='+', default=None, help='Optional labels, one per target input file')
    parser.add_argument('-o', '--output', default=None,
                        help='Optional output file name or basename. Default: comparison/compare_multi_<component>_diff.<format>')
    parser.add_argument('-f', '--format', choices=['mp4', 'gif', 'png'], default='mp4',
                        help='Output format. Default: mp4')
    parser.add_argument('-p', '--plots', choices=['vx', 'vy', 'vz', 'vxvy', 'vx&vy'], default='vxvy',
                        help='Components to compare. Default: vxvy')
    parser.add_argument('--t-start', type=float, default=None, help='Optional start time for comparison.')
    parser.add_argument('--t-end', type=float, default=None, help='Optional end time for comparison.')
    parser.add_argument('--xlim', nargs=2, type=float, metavar=('X_MIN', 'X_MAX'),
                        help='Optional x-axis viewport in km, for example: --xlim -2 2')
    parser.add_argument('--ylim', nargs=2, type=float, metavar=('Y_MIN', 'Y_MAX'),
                        help='Optional y-axis viewport in km, for example: --ylim 0 8')
    parser.add_argument('--fps', type=int, default=15, help='Frames per second. Default: 15')
    parser.add_argument('--max-frames', type=int, default=150,
                        help='Limit rendered frames by striding snapshots. Default: 150')
    parser.add_argument('--dpi', type=int, default=150, help='DPI for rendered outputs. Default: 150')
    parser.add_argument('--interpolation', default='bilinear',
                        choices=['nearest', 'bilinear', 'bicubic', 'none'],
                        help='imshow interpolation. Default: bilinear')
    parser.add_argument('--diff-vmax', type=float, default=None,
                        help='Optional fixed difference color scale. Default: dynamic per frame.')
    parser.add_argument('--time-tolerance', type=float, default=1e-10,
                        help='Allowed absolute snapshot-time mismatch. Default: 1e-10')
    parser.add_argument('--no-strict-grid', action='store_true',
                        help='Allow matching shapes with different x grids. Reference is resampled as needed.')
    parser.add_argument('--bitrate', type=int, default=1800, help='MP4 bitrate in kbps. Default: 1800')
    parser.add_argument('--codec', default='auto', help='FFmpeg codec. Default: auto uses h264')

    args = parser.parse_args()

    if args.labels is not None and len(args.labels) != len(args.input):
        print('ERROR: --labels must provide exactly one label per target input file.', file=sys.stderr)
        sys.exit(1)

    try:
        datasets = _build_multi_datasets(args)
        if len(datasets) < 2:
            raise ValueError('provide at least one target input file')
        _validate_datasets(
            datasets,
            strict_grid=not args.no_strict_grid,
            time_tolerance=args.time_tolerance,
            allow_resample=True,
        )
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)

    mode = datasets[0].meta.get('mode', 'II')
    components = _component_list(args.plots, mode)
    snap_times = _as_float_array(datasets[0].data, 'snap_times')
    frames, n_valid, stride = _select_frames(snap_times, args.t_start, args.t_end, args.max_frames)
    print(f"Comparing {len(datasets) - 1} dataset(s) against reference over {len(frames)} frames "
          f"(total snapshots in range: {n_valid}, stride: {stride})")
    print(f"Reference: {datasets[0].label}")

    _render_diff_grid(datasets, components, frames, args)
    print('Done.')


if __name__ == '__main__':
    main()
