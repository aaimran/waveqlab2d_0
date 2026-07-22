#!/usr/bin/env python3
# ruff: noqa: E402, I001
"""
Compare WaveQLab 2D wavefield output archives.

Usage:
    python3 auxiliary/wavefield_compare.py -i output/run_a.npz output/run_b.npz
    python3 auxiliary/wavefield_compare.py --ref output/ref.npz -i output/pml.npz
    python3 auxiliary/wavefield_compare.py --ref output/ref.npz -i output/pml.npz -p vxvy
    python3 auxiliary/wavefield_compare.py --ref output/ref.npz -i output/pml.npz -p vx
    python3 auxiliary/wavefield_compare.py --ref output/ref.npz -i output/pml.npz -p vy
    python3 auxiliary/wavefield_compare.py --ref output/ref.npz -i output/pml.npz --xlim -2 2 --ylim 0 8
    python3 auxiliary/wavefield_compare.py -i output/run_a.npz output/run_b.npz --csv -o comparison.mp4

Defaults:
    -f mp4
    -p vxvy
    --mode difference
    reference = first -i dataset, unless --ref is provided

Plot choices:
    -p vxvy  # default 2x3 matrix: ref-vx, vx, diff-vx / ref-vy, vy, diff-vy
    -p vx    # vx only
    -p vy    # vy only
    -p vx,vy # separate vx and vy outputs

Single-component plots use a 2x2 layout: Ref, Target, static Diff, dynamic Diff.
Use --diff-vmax to override the automatically computed static Diff scale.
Only two datasets are compared: one reference and one target.
"""

import argparse
import csv
import os
import shutil
import sys
from dataclasses import dataclass

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from output_loader import load_metadata, load_output


IMPORTANT_META_KEYS = (
    'mode',
    'fd_type',
    'fd_order',
    'response',
    'absorbing_method',
    'pml_width',
    'pml_apply_x',
    'pml_apply_y_bottom',
    'pml_apply_y_top',
    'cp',
    'cs',
    'rho',
)


@dataclass
class Dataset:
    path: str
    label: str
    data: object
    meta: dict


def _select_frames(snap_times, t_start, t_end, max_frames):
    n_snap = len(snap_times)
    t0 = float(snap_times[0]) if t_start is None else float(t_start)
    t1 = float(snap_times[-1]) if t_end is None else float(t_end)
    valid = np.nonzero((snap_times >= t0) & (snap_times <= t1))[0]
    if valid.size == 0:
        print(f"WARNING: no snapshot times found in range [{t0}, {t1}]. Using all snapshots.", file=sys.stderr)
        valid = np.arange(n_snap)
    stride = max(1, int(np.ceil(valid.size / max(1, int(max_frames)))))
    return valid[::stride], valid.size, stride


def _load_dataset(path, label):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"input file not found: {path}")
    data = load_output(path)
    meta = load_metadata(data)
    return Dataset(path=path, label=label, data=data, meta=meta)


def _default_labels(paths):
    labels = []
    seen = {}
    for path in paths:
        label = os.path.splitext(os.path.basename(path))[0]
        count = seen.get(label, 0)
        seen[label] = count + 1
        if count:
            label = f"{label}_{count + 1}"
        labels.append(label)
    return labels


def _build_datasets(args):
    if args.ref is None:
        if len(args.input) != 2:
            raise ValueError('provide exactly two input files, or use --ref with exactly one comparison file')
        if args.labels is not None and len(args.labels) != len(args.input):
            raise ValueError('--labels must provide exactly one label per input file')
        labels = args.labels or _default_labels(args.input)
        return [_load_dataset(path, label) for path, label in zip(args.input, labels, strict=True)]

    if len(args.input) != 1:
        raise ValueError('provide exactly one comparison input file with --ref')
    if args.labels is not None and len(args.labels) != len(args.input):
        raise ValueError('--labels must provide exactly one comparison label when --ref is used')

    ref_label = args.ref_label or os.path.splitext(os.path.basename(args.ref))[0]
    compare_labels = args.labels or _default_labels(args.input)
    datasets = [_load_dataset(args.ref, ref_label)]
    datasets.extend(_load_dataset(path, label) for path, label in zip(args.input, compare_labels, strict=True))
    return datasets


def _as_float_array(data, key):
    return np.asarray(data[key], dtype=np.float64)


def _stitched_x(data):
    return np.concatenate([data['x_l'], data['x_r'][1:]]).astype(np.float64)


def _y_grid(dataset):
    if 'y_fault' in dataset.data.files:
        return np.asarray(dataset.data['y_fault'], dtype=np.float64)
    ny = dataset.data['DomainOutput_l'].shape[1]
    return np.linspace(0.0, float(dataset.meta['Ly']), ny)


def _grid_atol(*arrays):
    spacings = []
    for arr in arrays:
        values = np.asarray(arr, dtype=np.float64)
        if values.size > 1:
            diffs = np.diff(values)
            nonzero = np.abs(diffs[np.abs(diffs) > 0.0])
            if nonzero.size:
                spacings.append(float(np.min(nonzero)))
    if not spacings:
        return 1e-10
    return max(1e-8 * min(spacings), 1e-7)


def _same_grid(ref, target):
    ref_x = _stitched_x(ref.data)
    target_x = _stitched_x(target.data)
    ref_y = _y_grid(ref)
    target_y = _y_grid(target)
    atol = _grid_atol(ref_x, target_x, ref_y, target_y)
    return (
        ref_x.shape == target_x.shape
        and ref_y.shape == target_y.shape
        and np.allclose(ref_x, target_x, atol=atol, rtol=0.0)
        and np.allclose(ref_y, target_y, atol=atol, rtol=0.0)
    )


def _resample_image(image, src_x, src_y, dst_x, dst_y):
    x_pass = np.empty((image.shape[0], dst_x.size), dtype=np.float64)
    for j in range(image.shape[0]):
        x_pass[j, :] = np.interp(dst_x, src_x, image[j, :])

    out = np.empty((dst_y.size, dst_x.size), dtype=np.float64)
    for i in range(dst_x.size):
        out[:, i] = np.interp(dst_y, src_y, x_pass[:, i])
    return out


def _reference_on_target_grid(ref_field, ref_dataset, target_dataset):
    if _same_grid(ref_dataset, target_dataset):
        return ref_field
    return _resample_image(
        ref_field,
        _stitched_x(ref_dataset.data),
        _y_grid(ref_dataset),
        _stitched_x(target_dataset.data),
        _y_grid(target_dataset),
    )


def _crop_field(field, dataset, xlim, ylim):
    x = _stitched_x(dataset.data)
    y = _y_grid(dataset)
    if xlim is None:
        x_mask = np.ones(x.shape, dtype=bool)
    else:
        x0, x1 = sorted((float(xlim[0]), float(xlim[1])))
        x_mask = (x >= x0) & (x <= x1)
    if ylim is None:
        y_mask = np.ones(y.shape, dtype=bool)
    else:
        y0, y1 = sorted((float(ylim[0]), float(ylim[1])))
        y_mask = (y >= y0) & (y <= y1)
    if not np.any(x_mask) or not np.any(y_mask):
        raise ValueError('subdomain selection is empty; check --xlim/--ylim')
    return field[np.ix_(y_mask, x_mask)]


def _validate_datasets(datasets, strict_grid, time_tolerance, allow_resample):
    ref = datasets[0]
    ref_mode = ref.meta.get('mode', 'II')
    ref_l = ref.data['DomainOutput_l']
    ref_r = ref.data['DomainOutput_r']
    ref_times = _as_float_array(ref.data, 'snap_times')

    for ds in datasets[1:]:
        mode = ds.meta.get('mode', 'II')
        if mode != ref_mode:
            raise ValueError(f"mode mismatch: {ref.label} has {ref_mode}, {ds.label} has {mode}")

        if ds.data['DomainOutput_l'].shape != ref_l.shape:
            if allow_resample:
                print(
                    f"WARNING: left-domain shape differs; reference will be resampled for {ds.label}: "
                    f"{ref.label} {ref_l.shape}, {ds.label} {ds.data['DomainOutput_l'].shape}",
                    file=sys.stderr,
                )
            else:
                raise ValueError(
                    f"left-domain shape mismatch: {ref.label} {ref_l.shape}, "
                    f"{ds.label} {ds.data['DomainOutput_l'].shape}")
        if ds.data['DomainOutput_r'].shape != ref_r.shape:
            if allow_resample:
                print(
                    f"WARNING: right-domain shape differs; reference will be resampled for {ds.label}: "
                    f"{ref.label} {ref_r.shape}, {ds.label} {ds.data['DomainOutput_r'].shape}",
                    file=sys.stderr,
                )
            else:
                raise ValueError(
                    f"right-domain shape mismatch: {ref.label} {ref_r.shape}, "
                    f"{ds.label} {ds.data['DomainOutput_r'].shape}")

        ds_times = _as_float_array(ds.data, 'snap_times')
        if ds_times.shape != ref_times.shape or not np.allclose(ds_times, ref_times, atol=time_tolerance, rtol=0.0):
            raise ValueError(f"snapshot times differ between {ref.label} and {ds.label}")

        if strict_grid and not allow_resample:
            for key in ('x_l', 'x_r'):
                ref_grid = _as_float_array(ref.data, key)
                ds_grid = _as_float_array(ds.data, key)
                atol = _grid_atol(ref_grid, ds_grid)
                if ref_grid.shape != ds_grid.shape or not np.allclose(ref_grid, ds_grid, atol=atol, rtol=0.0):
                    raise ValueError(f"{key} grid differs between {ref.label} and {ds.label}")
            if not _same_grid(ref, ds):
                raise ValueError(f"saved output grid differs between {ref.label} and {ds.label}")
        elif strict_grid and allow_resample and not _same_grid(ref, ds):
            print(f"WARNING: saved output grid differs; reference will be resampled for {ds.label}", file=sys.stderr)

    for key in IMPORTANT_META_KEYS:
        ref_value = ref.meta.get(key)
        different = [
            f"{ds.label}={ds.meta.get(key)}"
            for ds in datasets[1:]
            if ds.meta.get(key) != ref_value
        ]
        if different:
            print(
                f"WARNING: metadata differs for {key}: {ref.label}={ref_value}, "
                + ', '.join(different),
                file=sys.stderr,
            )


def _component_list(plots, mode):
    if plots == 'vx&vy':
        plots = 'vxvy'
    if mode == 'III' and plots in ('vx', 'vy', 'vx,vy', 'vxvy'):
        print("WARNING: Simulation mode is III (anti-plane), which only has vz. Forcing plots='vz'.", file=sys.stderr)
        return ['vz']
    if plots == 'vx,vy':
        return ['vx', 'vy']
    if plots == 'vxvy':
        return ['vxvy']
    return [plots]


def _metric_components(components):
    if components == ['vxvy']:
        return ['vx', 'vy']
    return components


def _component_index(component):
    if component == 'vx':
        return 0
    if component == 'vy':
        return 1
    return 0


def _make_stitcher(DO_l, DO_r):
    ny = DO_l.shape[1]
    nx_total = DO_l.shape[0] + DO_r.shape[0] - 1
    frame = np.empty((ny, nx_total), dtype=np.result_type(DO_l.dtype, DO_r.dtype))

    def stitch(idx, fi_idx):
        frame[:, :DO_l.shape[0]] = DO_l[:, :, idx, fi_idx].T
        frame[:, DO_l.shape[0]:] = DO_r[1:, :, idx, fi_idx].T
        return frame

    return stitch


def _field_vmax(datasets, frames, fi_idx, user_vmax, xlim, ylim):
    if user_vmax is not None:
        return float(user_vmax)
    val_max = 0.0
    stitchers = [_make_stitcher(ds.data['DomainOutput_l'], ds.data['DomainOutput_r']) for ds in datasets]
    for ds, stitch in zip(datasets, stitchers, strict=True):
        for frame_idx in frames:
            field = _crop_field(stitch(frame_idx, fi_idx), ds, xlim, ylim)
            val_max = max(val_max, float(np.abs(field).max()))
    vmax = 1.1 * val_max
    return vmax if vmax != 0.0 else 1.0


def _diff_vmax(datasets, frames, fi_idx, user_vmax, xlim, ylim):
    if user_vmax is not None:
        return float(user_vmax)
    stitchers = [_make_stitcher(ds.data['DomainOutput_l'], ds.data['DomainOutput_r']) for ds in datasets]
    val_max = 0.0
    for frame_idx in frames:
        ref = stitchers[0](frame_idx, fi_idx).copy()
        for ds, stitch in zip(datasets[1:], stitchers[1:], strict=True):
            target = stitch(frame_idx, fi_idx)
            ref_on_target = _reference_on_target_grid(ref, datasets[0], ds)
            diff = _crop_field(target - ref_on_target, ds, xlim, ylim)
            val_max = max(val_max, float(np.abs(diff).max()))
    vmax = 1.1 * val_max
    return vmax if vmax != 0.0 else 1.0


def _metrics_for_pair(ref_field, cmp_field):
    diff = cmp_field - ref_field
    l2_abs = float(np.sqrt(np.sum(diff * diff)))
    ref_l2 = float(np.sqrt(np.sum(ref_field * ref_field)))
    linf_abs = float(np.max(np.abs(diff)))
    ref_linf = float(np.max(np.abs(ref_field)))
    return {
        'l2_abs': l2_abs,
        'l2_rel': l2_abs / ref_l2 if ref_l2 > 0.0 else 0.0,
        'linf_abs': linf_abs,
        'linf_rel': linf_abs / ref_linf if ref_linf > 0.0 else 0.0,
        'mean_abs': float(np.mean(np.abs(diff))),
    }


def _write_metrics(datasets, components, frames, out_path, xlim=None, ylim=None):
    snap_times = _as_float_array(datasets[0].data, 'snap_times')
    stitchers = [_make_stitcher(ds.data['DomainOutput_l'], ds.data['DomainOutput_r']) for ds in datasets]

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w', newline='') as handle:
        fieldnames = [
            'reference',
            'dataset',
            'component',
            'frame_index',
            'time',
            'l2_abs',
            'l2_rel',
            'linf_abs',
            'linf_rel',
            'mean_abs',
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for component in components:
            fi_idx = _component_index(component)
            for frame_idx in frames:
                ref_field = stitchers[0](frame_idx, fi_idx).copy()
                for ds, stitch in zip(datasets[1:], stitchers[1:], strict=True):
                    cmp_field = stitch(frame_idx, fi_idx)
                    ref_on_target = _reference_on_target_grid(ref_field, datasets[0], ds)
                    cmp_field = _crop_field(cmp_field, ds, xlim, ylim)
                    ref_on_target = _crop_field(ref_on_target, ds, xlim, ylim)
                    row = {
                        'reference': datasets[0].label,
                        'dataset': ds.label,
                        'component': component,
                        'frame_index': int(frame_idx),
                        'time': float(snap_times[frame_idx]),
                    }
                    row.update(_metrics_for_pair(ref_on_target, cmp_field))
                    writer.writerow(row)
    print(f"Saved metrics: {out_path}")


def _dataset_extent(dataset):
    x_stitched = _stitched_x(dataset.data)
    return [float(x_stitched[0]), float(x_stitched[-1]), float(dataset.meta['Ly']), 0.0]


def _output_path(args, component, suffix):
    if args.output:
        base, ext = os.path.splitext(args.output)
        if ext.lower() in ('.mp4', '.gif', '.csv', '.png'):
            if suffix == 'metrics':
                if ext.lower() == '.csv':
                    return args.output
                return f"{base}_metrics.csv"
            if component == 'vxvy':
                return args.output
            return f"{base}_{component}{ext}"
        if suffix == 'metrics':
            return f"{args.output}.csv" if args.format == 'csv' else f"{args.output}_metrics.csv"
        return f"{args.output}.{args.format}"

    out_dir = 'comparison'
    os.makedirs(out_dir, exist_ok=True)
    if suffix == 'metrics':
        return os.path.join(out_dir, 'compare_metrics.csv')
    return os.path.join(out_dir, f"compare_{component}_{suffix}.{args.format}")


def _dynamic_vmax(field, dataset, xlim, ylim):
    vmax = float(np.max(np.abs(_crop_field(field, dataset, xlim, ylim))))
    return vmax if vmax > 0.0 else 1.0


def _format_title(custom_title, default_title, time_value):
    time_text = f't = {float(time_value):.2f} s'
    if custom_title:
        if '<Time>' in custom_title:
            return custom_title.replace('<Time>', time_text)
        return f'{custom_title} | {time_text}'
    return f'{default_title} | {time_text}'


def _render_difference(datasets, component, frames, args):
    fi_idx = _component_index(component)
    snap_times = _as_float_array(datasets[0].data, 'snap_times')
    unit_str = 'km/s' if datasets[0].meta.get('simulation_type', '').upper() == 'POINTSOURCE' else 'm/s'
    stitchers = [_make_stitcher(ds.data['DomainOutput_l'], ds.data['DomainOutput_r']) for ds in datasets]

    field_vmax = _field_vmax(datasets, frames, fi_idx, args.vmax, args.xlim, args.ylim)
    diff_vmax = _diff_vmax(datasets, frames, fi_idx, args.diff_vmax, args.xlim, args.ylim)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.4), squeeze=False)
    panel_specs = (
        ('field', 'Ref', 0),
        ('field', 'Target', 1),
        ('diff_static', 'Diff (Static Color Bar)', 1),
        ('diff_dynamic', 'Diff (Dynamic Color Bar)', 1),
    )

    ref_initial = stitchers[0](frames[0], fi_idx).copy()
    images = []
    for ax, (kind, panel_title, dataset_idx) in zip(axes.flat, panel_specs, strict=True):
        dataset = datasets[dataset_idx]
        stitch = stitchers[dataset_idx]
        if kind == 'field':
            img = stitch(frames[0], fi_idx).copy()
            vmax = field_vmax
            label = f'{component} [{unit_str}]'
        else:
            img = stitch(frames[0], fi_idx).copy() - _reference_on_target_grid(ref_initial, datasets[0], dataset)
            vmax = (
                _dynamic_vmax(img, dataset, args.xlim, args.ylim)
                if kind == 'diff_dynamic' else diff_vmax
            )
            label = f'delta {component} [{unit_str}]'
        im = ax.imshow(
            img,
            aspect='auto',
            extent=_dataset_extent(dataset),
            cmap='seismic',
            vmin=-vmax,
            vmax=vmax,
            interpolation=args.interpolation,
        )
        ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
        ax.set_title(panel_title)
        ax.set_xlabel('x [km]')
        ax.set_ylabel('y [km]')
        if args.xlim is not None:
            ax.set_xlim(args.xlim[0], args.xlim[1])
        if args.ylim is not None:
            ax.set_ylim(args.ylim[1], args.ylim[0])
        fig.colorbar(im, ax=ax, label=label)
        images.append((im, kind, dataset_idx))

    title = fig.suptitle(
        _format_title(
            args.title,
            f"Wavefield compare ({component}) | reference={datasets[0].label}",
            snap_times[frames[0]],
        ),
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    def _update(frame_idx):
        ref = stitchers[0](frame_idx, fi_idx).copy()
        artists = [title]
        for im, kind, dataset_idx in images:
            stitch = stitchers[dataset_idx]
            img = stitch(frame_idx, fi_idx)
            if kind.startswith('diff'):
                diff = img - _reference_on_target_grid(ref, datasets[0], datasets[dataset_idx])
                im.set_data(diff)
                if kind == 'diff_dynamic':
                    vmax = _dynamic_vmax(diff, datasets[dataset_idx], args.xlim, args.ylim)
                    im.set_clim(-vmax, vmax)
            else:
                im.set_data(img)
            artists.append(im)
        title.set_text(_format_title(
            args.title,
            f"Wavefield compare ({component}) | reference={datasets[0].label}",
            snap_times[frame_idx],
        ))
        return artists

    ani = animation.FuncAnimation(fig, _update, frames=frames, blit=False)
    out_path = _output_path(args, component, 'diff')
    print(f"Rendering {component} comparison: {out_path}")

    if args.format == 'mp4':
        try:
            if shutil.which('ffmpeg'):
                codec = args.codec
                if codec == 'auto':
                    codec = 'h264'
                writer = animation.FFMpegWriter(
                    fps=args.fps,
                    codec=codec,
                    bitrate=args.bitrate,
                    extra_args=['-pix_fmt', 'yuv420p'],
                )
                ani.save(out_path, writer=writer, dpi=args.dpi)
            else:
                gif_path = os.path.splitext(out_path)[0] + '.gif'
                print("WARNING: ffmpeg not found. Falling back to GIF.", file=sys.stderr)
                ani.save(gif_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
                out_path = gif_path
        except Exception as exc:
            gif_path = os.path.splitext(out_path)[0] + '.gif'
            print(f"WARNING: failed to write MP4: {exc}. Falling back to GIF.", file=sys.stderr)
            ani.save(gif_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
            out_path = gif_path
    elif args.format == 'gif':
        ani.save(out_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
    else:
        fig.savefig(out_path, dpi=args.dpi, bbox_inches='tight')

    plt.close(fig)
    print(f"Saved: {out_path}")


def _render_vxvy_matrix(datasets, frames, args):
    snap_times = _as_float_array(datasets[0].data, 'snap_times')
    unit_str = 'km/s' if datasets[0].meta.get('simulation_type', '').upper() == 'POINTSOURCE' else 'm/s'
    stitchers = [_make_stitcher(ds.data['DomainOutput_l'], ds.data['DomainOutput_r']) for ds in datasets]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), squeeze=False)
    panels = []
    for row, component in enumerate(('vx', 'vy')):
        fi_idx = _component_index(component)
        field_vmax = _field_vmax(datasets, frames, fi_idx, args.vmax, args.xlim, args.ylim)
        ref_field = stitchers[0](frames[0], fi_idx).copy()
        target_field = stitchers[1](frames[0], fi_idx).copy()
        ref_on_target = _reference_on_target_grid(ref_field, datasets[0], datasets[1])
        diff_field = target_field - ref_on_target
        diff_vmax = (
            _dynamic_vmax(diff_field, datasets[1], args.xlim, args.ylim)
            if args.diff_vmax is None else float(args.diff_vmax)
        )
        specs = (
            (f'Ref {component}', ref_field, datasets[0], field_vmax, f'{component} [{unit_str}]', 'ref'),
            (component, target_field, datasets[1], field_vmax, f'{component} [{unit_str}]', 'target'),
            (f'Diff {component}', diff_field, datasets[1], diff_vmax, f'delta {component} [{unit_str}]', 'diff'),
        )
        for col, (panel_title, img, dataset, vmax, label, kind) in enumerate(specs):
            ax = axes[row, col]
            im = ax.imshow(
                img,
                aspect='auto',
                extent=_dataset_extent(dataset),
                cmap='seismic',
                vmin=-vmax,
                vmax=vmax,
                interpolation=args.interpolation,
            )
            ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
            ax.set_title(panel_title)
            ax.set_xlabel('x [km]')
            ax.set_ylabel('y [km]')
            if args.xlim is not None:
                ax.set_xlim(args.xlim[0], args.xlim[1])
            if args.ylim is not None:
                ax.set_ylim(args.ylim[1], args.ylim[0])
            fig.colorbar(im, ax=ax, label=label)
            panels.append((im, kind, fi_idx, dataset))

    title = fig.suptitle(
        _format_title(
            args.title,
            f"Wavefield compare | reference={datasets[0].label}",
            snap_times[frames[0]],
        ),
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    def _update(frame_idx):
        artists = [title]
        ref_cache = {}
        for im, kind, fi_idx, dataset in panels:
            if fi_idx not in ref_cache:
                ref_cache[fi_idx] = stitchers[0](frame_idx, fi_idx).copy()
            ref_field = ref_cache[fi_idx]
            if kind == 'ref':
                im.set_data(ref_field)
            elif kind == 'target':
                im.set_data(stitchers[1](frame_idx, fi_idx))
            else:
                diff = stitchers[1](frame_idx, fi_idx) - _reference_on_target_grid(
                    ref_field, datasets[0], dataset)
                im.set_data(diff)
                if args.diff_vmax is None:
                    vmax = _dynamic_vmax(diff, dataset, args.xlim, args.ylim)
                    im.set_clim(-vmax, vmax)
            artists.append(im)
        title.set_text(_format_title(
            args.title,
            f"Wavefield compare | reference={datasets[0].label}",
            snap_times[frame_idx],
        ))
        return artists

    ani = animation.FuncAnimation(fig, _update, frames=frames, blit=False)
    out_path = _output_path(args, 'vxvy', 'diff')
    print(f"Rendering vx/vy comparison matrix: {out_path}")
    _save_animation_or_figure(fig, ani, out_path, args)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _save_animation_or_figure(fig, ani, out_path, args):
    if args.format == 'mp4':
        try:
            if shutil.which('ffmpeg'):
                codec = args.codec
                if codec == 'auto':
                    codec = 'h264'
                writer = animation.FFMpegWriter(
                    fps=args.fps,
                    codec=codec,
                    bitrate=args.bitrate,
                    extra_args=['-pix_fmt', 'yuv420p'],
                )
                ani.save(out_path, writer=writer, dpi=args.dpi)
            else:
                gif_path = os.path.splitext(out_path)[0] + '.gif'
                print("WARNING: ffmpeg not found. Falling back to GIF.", file=sys.stderr)
                ani.save(gif_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
        except Exception as exc:
            gif_path = os.path.splitext(out_path)[0] + '.gif'
            print(f"WARNING: failed to write MP4: {exc}. Falling back to GIF.", file=sys.stderr)
            ani.save(gif_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
    elif args.format == 'gif':
        ani.save(out_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
    else:
        fig.savefig(out_path, dpi=args.dpi, bbox_inches='tight')


def main():
    parser = argparse.ArgumentParser(
        description='Compare two WaveQLab 2D wavefield output archives.',
        epilog=(
            "Examples:\n"
            "  Default MP4 vx/vy difference against the first input:\n"
            "    python3 auxiliary/wavefield_compare.py -i output/a.npz output/b.npz\n"
            "  Explicit reference against one run:\n"
            "    python3 auxiliary/wavefield_compare.py --ref output/ref.npz "
            "-i output/pml.npz\n"
            "  Default vx/vy matrix explicitly:\n"
            "    python3 auxiliary/wavefield_compare.py --ref output/ref.npz "
            "-i output/pml.npz -p vxvy\n"
            "  vx only:\n"
            "    python3 auxiliary/wavefield_compare.py --ref output/ref.npz "
            "-i output/pml.npz -p vx\n"
            "  vy only:\n"
            "    python3 auxiliary/wavefield_compare.py --ref output/ref.npz "
            "-i output/pml.npz -p vy\n"
            "  Explicit reference over a viewport/subdomain:\n"
            "    python3 auxiliary/wavefield_compare.py --ref output/ref.npz "
            "-i output/pml.npz --xlim -2 2 --ylim 0 8\n"
            "  Fixed difference color scale:\n"
            "    python3 auxiliary/wavefield_compare.py --ref output/ref.npz "
            "-i output/pml.npz --diff-vmax 1e-4\n"
            "  Write optional metrics next to the plot/movie:\n"
            "    python3 auxiliary/wavefield_compare.py -i output/a.npz output/b.npz --csv\n"
            "  Metrics only:\n"
            "    python3 auxiliary/wavefield_compare.py -i output/a.npz output/b.npz -f csv -o metrics.csv\n"
            "\n"
            "Plot choices: -p vxvy is the default 2x3 matrix; -p vx and -p vy render one component; "
            "-p vx,vy writes separate vx and vy outputs.\n"
            "Defaults: -f mp4, -p vxvy, --mode difference. "
            "Single-component plots show both a static and a dynamic Diff colorbar; "
            "--diff-vmax overrides the static scale.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('-i', '--input', nargs='+', required=True,
                        help='Output files to compare. With --ref, provide one comparison file. Without --ref, provide exactly two files and the first is the reference.')
    parser.add_argument('--ref', default=None, help='Optional explicit reference .npz/.h5/.hdf5 file')
    parser.add_argument('--ref-label', default=None, help='Optional label for --ref. Default: reference file basename')
    parser.add_argument('-title', '--title', default=None,
                        help='Optional figure title. Use <Time> for the live timestamp; if omitted, time is appended automatically.')
    parser.add_argument('-o', '--output', default=None,
                        help='Optional output file name. If no extension is given, the selected format is appended. Default: comparison/compare_<component>_diff.<format>')
    parser.add_argument('-f', '--format', choices=['mp4', 'gif', 'png', 'csv'], default='mp4',
                        help='Output format. Default: mp4')
    parser.add_argument('-p', '--plots', choices=['vx', 'vy', 'vz', 'vx,vy', 'vxvy', 'vx&vy'], default='vxvy',
                        help='Components to compare: vxvy matrix, vx only, vy only, vx,vy separate outputs, or vz for Mode III. Default: vxvy')
    parser.add_argument('--mode', choices=['difference', 'metrics'], default='difference',
                        help='Comparison mode. Default: difference')
    parser.add_argument('--csv', action='store_true',
                        help='Also write CSV metrics next to the rendered comparison. Metrics are only written by default with -f csv or --mode metrics.')
    parser.add_argument('--labels', nargs='+', default=None, help='Optional labels, one per input file')
    parser.add_argument('--t-start', type=float, default=None, help='Optional start time for comparison.')
    parser.add_argument('--t-end', type=float, default=None, help='Optional end time for comparison.')
    parser.add_argument('--xlim', nargs=2, type=float, metavar=('X_MIN', 'X_MAX'),
                        help='Optional x-axis viewport in km, for example: --xlim -2 2')
    parser.add_argument('--ylim', nargs=2, type=float, metavar=('Y_MIN', 'Y_MAX'),
                        help='Optional y-axis viewport in km, for example: --ylim 0 8')
    parser.add_argument('--fps', type=int, default=15, help='Frames per second. Default: 15')
    parser.add_argument('--max-frames', type=int, default=150,
                        help='Limit rendered/metric frames by striding snapshots. Default: 150')
    parser.add_argument('--dpi', type=int, default=150, help='DPI for rendered outputs. Default: 150')
    parser.add_argument('--interpolation', default='bilinear',
                        choices=['nearest', 'bilinear', 'bicubic', 'none'],
                        help='imshow interpolation. Default: bilinear')
    parser.add_argument('--vmax', type=float, default=None, help='Optional field color scale limit.')
    parser.add_argument('--diff-vmax', type=float, default=None, help='Optional difference color scale limit.')
    parser.add_argument('--time-tolerance', type=float, default=1e-10,
                        help='Allowed absolute snapshot-time mismatch. Default: 1e-10')
    parser.add_argument('--no-strict-grid', action='store_true',
                        help='Allow matching shapes with different x grids. Default requires identical grids.')
    parser.add_argument('--bitrate', type=int, default=1800, help='MP4 bitrate in kbps. Default: 1800')
    parser.add_argument('--codec', default='auto', help='FFmpeg codec. Default: auto uses h264')

    args = parser.parse_args()

    try:
        datasets = _build_datasets(args)
        _validate_datasets(
            datasets,
            strict_grid=not args.no_strict_grid,
            time_tolerance=args.time_tolerance,
            allow_resample=args.ref is not None or args.no_strict_grid,
        )
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)

    mode = datasets[0].meta.get('mode', 'II')
    components = _component_list(args.plots, mode)
    snap_times = _as_float_array(datasets[0].data, 'snap_times')
    frames, n_valid, stride = _select_frames(snap_times, args.t_start, args.t_end, args.max_frames)
    print(f"Comparing {len(datasets)} datasets over {len(frames)} frames "
          f"(total snapshots in range: {n_valid}, stride: {stride})")
    print(f"Reference: {datasets[0].label}")

    metrics_path = _output_path(args, components[0], 'metrics')
    if args.format == 'csv' or args.mode == 'metrics':
        _write_metrics(datasets, _metric_components(components), frames, metrics_path, xlim=args.xlim, ylim=args.ylim)
        return

    if components == ['vxvy']:
        _render_vxvy_matrix(datasets, frames, args)
    else:
        for component in components:
            _render_difference(datasets, component, frames, args)

    if args.csv:
        _write_metrics(datasets, _metric_components(components), frames, metrics_path, xlim=args.xlim, ylim=args.ylim)
    print('Done.')


if __name__ == '__main__':
    main()
