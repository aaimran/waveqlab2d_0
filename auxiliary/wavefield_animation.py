#!/usr/bin/env python3
"""
Wavefield Animation Generator for WaveQLab 2D
=============================================
Usage:
    python3 auxiliary/wavefield_animation.py -i output/fname.npz
    python3 auxiliary/wavefield_animation.py -i output/fname.npz -p vx
    python3 auxiliary/wavefield_animation.py -i output/fname.h5 -f gif -p vx,vy --t-start 0.6 --t-end 2.2
    python3 auxiliary/wavefield_animation.py -i output/fname.npz -o animation/custom.mp4

Fast preview:
    python3 auxiliary/wavefield_animation.py -i output/fname.npz -p vy \
        --max-frames 80 --dpi 90 --interpolation nearest

Higher-quality render:
    python3 auxiliary/wavefield_animation.py -i output/fname.npz -p vy \
        --max-frames 200 --dpi 150 --interpolation bilinear --bitrate 2400
"""

import argparse
import os
import shutil
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from output_loader import load_metadata, load_output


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


def _component_vmax(DO_l, DO_r, frames, fi_idx, user_vmax):
    if user_vmax is not None:
        return float(user_vmax)
    # Scaling from rendered frames is much faster than scanning every snapshot
    # in large archives and matches what the viewer will actually see.
    val_max = max(
        np.abs(DO_l[:, :, frames, fi_idx]).max(),
        np.abs(DO_r[:, :, frames, fi_idx]).max(),
    )
    vmax_val = float(val_max) * 1.1
    return vmax_val if vmax_val != 0.0 else 1.0


def _make_stitcher(DO_l, DO_r):
    ny = DO_l.shape[1]
    nx_total = DO_l.shape[0] + DO_r.shape[0] - 1
    frame = np.empty((ny, nx_total), dtype=np.result_type(DO_l.dtype, DO_r.dtype))

    def stitch(idx, fi_idx):
        frame[:, :DO_l.shape[0]] = DO_l[:, :, idx, fi_idx].T
        frame[:, DO_l.shape[0]:] = DO_r[1:, :, idx, fi_idx].T
        return frame

    return stitch


def main():
    parser = argparse.ArgumentParser(
        description='Generate 2D wavefield propagation animations from simulation output.',
        epilog=(
            "Examples:\n"
            "  Default MP4 vx/vy render:\n"
            "    python3 auxiliary/wavefield_animation.py -i output/fname.npz\n"
            "  Fast preview:\n"
            "    python3 auxiliary/wavefield_animation.py -i output/fname.npz "
            "-p vy --max-frames 80 --dpi 90 --interpolation nearest\n"
            "  Time-windowed MP4:\n"
            "    python3 auxiliary/wavefield_animation.py -i output/fname.npz "
            "-p vx --t-start 0.6 --t-end 2.2 -f mp4\n"
            "  Side-by-side vx/vy:\n"
            "    python3 auxiliary/wavefield_animation.py -i output/fname.npz "
            "-o animation/custom.mp4\n"
            "  Higher quality:\n"
            "    python3 auxiliary/wavefield_animation.py -i output/fname.npz "
            "-p vy --max-frames 200 --dpi 150 --interpolation bilinear --bitrate 2400\n"
            "  Zoomed viewport:\n"
            "    python3 auxiliary/wavefield_animation.py -i output/fname.npz "
            "--xlim -2 2 --ylim 0 8\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('-i', '--input', required=True, help='Path to the input .npz or .h5 file')
    parser.add_argument('-f', '--format', choices=['mp4', 'gif'], default='mp4', help='Output video format (mp4 or gif). Default: mp4')
    parser.add_argument('-o', '--output', default=None, help='Optional output file path. Default: animation/<input_basename>_<component>.<format>')
    parser.add_argument('-p', '--plots', choices=['vx', 'vy', 'vz', 'vx,vy', 'vxvy', 'vx&vy'], default='vxvy',
                        help='Plots to generate: vx, vy, vz, vx,vy (separate files), or vxvy (side-by-side). Default: vxvy')
    parser.add_argument('--vmax', type=float, default=None, help='Optional color scale limit. Auto-scaled if not specified.')
    parser.add_argument('--t-start', type=float, default=None, help='Optional start time for the animation.')
    parser.add_argument('--t-end', type=float, default=None, help='Optional end time for the animation.')
    parser.add_argument('--xlim', nargs=2, type=float, metavar=('X_MIN', 'X_MAX'),
                        help='Optional x-axis viewport in km, for example: --xlim -2 2')
    parser.add_argument('--ylim', nargs=2, type=float, metavar=('Y_MIN', 'Y_MAX'),
                        help='Optional y-axis viewport in km, for example: --ylim 0 8')
    parser.add_argument('--fps', type=int, default=15, help='Frames per second. Default: 15')
    parser.add_argument('--max-frames', type=int, default=150,
                        help='Limit animation to this many frames by striding snapshots. Lower is faster. Default: 150')
    parser.add_argument('--dpi', type=int, default=150, help='DPI of the output animation. Default: 150')
    parser.add_argument('--interpolation', default='bilinear',
                        choices=['nearest', 'bilinear', 'bicubic', 'none'],
                        help='imshow interpolation. Use nearest/none for faster rendering; bilinear is smoother. Default: bilinear')
    parser.add_argument('--bitrate', type=int, default=1800,
                        help='MP4 bitrate in kbps. Higher improves quality and file size. Default: 1800')
    parser.add_argument('--codec', default='auto',
                        help='FFmpeg codec. Default: auto prefers h264_videotoolbox, libx264, then h264')
    parser.add_argument('--ffmpeg-preset', default='veryfast',
                        help='FFmpeg preset for codecs that support it. Default: veryfast')

    args = parser.parse_args()

    # Verify input file exists
    if not os.path.isfile(args.input):
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading simulation data: {args.input}")
    try:
        data = load_output(args.input)
        meta = load_metadata(data)
    except Exception as e:
        print(f"ERROR: failed to load or parse input file: {e}", file=sys.stderr)
        sys.exit(1)

    mode = meta.get('mode', 'II')

    # Resolve legacy spelling before mode-specific validation.
    plots = args.plots
    if plots == 'vx&vy':
        plots = 'vxvy'

    # Validate component choice against simulation mode
    if mode == 'III' and plots in ['vx', 'vy', 'vx,vy', 'vxvy']:
        print("WARNING: Simulation mode is III (anti-plane), which only has vz. Forcing plots='vz'.", file=sys.stderr)
        plots = 'vz'

    # Determine list of animations to render
    to_render = []
    if plots == 'vx,vy':
        to_render = ['vx', 'vy']
    else:
        to_render = [plots]

    for item in to_render:
        # Determine output path
        if args.output:
            if len(to_render) > 1:
                base, ext = os.path.splitext(args.output)
                out_path = f"{base}_{item}{ext}"
            else:
                out_path = args.output
            _, ext = os.path.splitext(out_path.lower())
            fmt = ext[1:] if ext in ['.mp4', '.gif'] else args.format
        else:
            # Default to animation/ folder
            out_dir = 'animation'
            os.makedirs(out_dir, exist_ok=True)
            basename = os.path.splitext(os.path.basename(args.input))[0]
            fmt = args.format
            out_path = os.path.join(out_dir, f"{basename}_{item}.{fmt}")

        print(f"\nGenerating animation for: {item}")
        print(f"Output path: {out_path} (format: {fmt})")

        # Load arrays
        DO_l = data['DomainOutput_l']   # (nx, ny, n_snap, nf)
        DO_r = data['DomainOutput_r']
        x_l = data['x_l']
        x_r = data['x_r']
        snap_times = data['snap_times']
        Ly = float(meta['Ly'])

        frames, n_valid, stride = _select_frames(
            np.asarray(snap_times, dtype=np.float64),
            args.t_start,
            args.t_end,
            args.max_frames,
        )
        print(f"Animating {len(frames)} frames of {item} (total snapshots in range: {n_valid}, stride: {stride})")

        unit_str = "km/s" if meta.get('simulation_type', '').upper() == 'POINTSOURCE' else "m/s"

        # Drop the duplicated x = 0 column from the right domain so the stitched
        # image contains 2*nx - 1 unique x positions.
        x_stitched = np.concatenate([x_l, x_r[1:]])
        x_extent = [float(x_stitched[0]), float(x_stitched[-1])]

        stitch = _make_stitcher(DO_l, DO_r)

        if item == 'vxvy':
            # Side-by-side plot of vx and vy (Mode II only)
            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5))

            # vx (index 0)
            vmax_x = _component_vmax(DO_l, DO_r, frames, 0, args.vmax)

            img_x = stitch(frames[0], 0).copy()
            im0 = ax0.imshow(img_x, aspect='auto', extent=[x_extent[0], x_extent[1], Ly, 0],
                            cmap='seismic', vmin=-vmax_x, vmax=vmax_x, interpolation=args.interpolation)
            ax0.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
            fig.colorbar(im0, ax=ax0, label=f'vx [{unit_str}]')
            ax0.set_xlabel('x [km]')
            ax0.set_ylabel('y [km]')
            ax0.set_title('v_x (Horizontal Velocity)')
            if args.xlim is not None:
                ax0.set_xlim(args.xlim[0], args.xlim[1])
            if args.ylim is not None:
                ax0.set_ylim(args.ylim[1], args.ylim[0])

            # vy (index 1)
            vmax_y = _component_vmax(DO_l, DO_r, frames, 1, args.vmax)

            stitch_y = _make_stitcher(DO_l, DO_r)
            img_y = stitch_y(frames[0], 1).copy()
            im1 = ax1.imshow(img_y, aspect='auto', extent=[x_extent[0], x_extent[1], Ly, 0],
                            cmap='seismic', vmin=-vmax_y, vmax=vmax_y, interpolation=args.interpolation)
            ax1.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
            fig.colorbar(im1, ax=ax1, label=f'vy [{unit_str}]')
            ax1.set_xlabel('x [km]')
            ax1.set_ylabel('y [km]')
            ax1.set_title('v_y (Vertical Velocity)')
            if args.xlim is not None:
                ax1.set_xlim(args.xlim[0], args.xlim[1])
            if args.ylim is not None:
                ax1.set_ylim(args.ylim[1], args.ylim[0])

            title = fig.suptitle(f'Wavefield | fric={meta["fric_law"]} | t = {float(snap_times[frames[0]]):.2f} s', y=0.98)
            fig.tight_layout()

            def _update(k, im0=im0, im1=im1, title=title,
                        stitch=stitch, stitch_y=stitch_y, snap_times=snap_times):
                im0.set_data(stitch(k, 0))
                im1.set_data(stitch_y(k, 1))
                title.set_text(
                    f'Wavefield | fric={meta["fric_law"]} | t = {float(snap_times[k]):.2f} s')
                return [im0, im1, title]

        else:
            # Single component plot (vx, vy, or vz)
            fig, ax = plt.subplots(figsize=(8, 5))

            if item == 'vx':
                fi_idx = 0
                comp_name = "vx"
            elif item == 'vy':
                fi_idx = 1
                comp_name = "vy"
            else:  # vz
                fi_idx = 0
                comp_name = "vz"

            vmax_val = _component_vmax(DO_l, DO_r, frames, fi_idx, args.vmax)

            img = stitch(frames[0], fi_idx).copy()
            im = ax.imshow(img, aspect='auto', extent=[x_extent[0], x_extent[1], Ly, 0],
                           cmap='seismic', vmin=-vmax_val, vmax=vmax_val, interpolation=args.interpolation)
            ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
            fig.colorbar(im, ax=ax, label=f'{comp_name} [{unit_str}]')
            ax.set_xlabel('x [km]')
            ax.set_ylabel('y [km]')
            title = ax.set_title(f'Wavefield ({comp_name}) | fric={meta["fric_law"]} | t = {float(snap_times[frames[0]]):.2f} s')
            if args.xlim is not None:
                ax.set_xlim(args.xlim[0], args.xlim[1])
            if args.ylim is not None:
                ax.set_ylim(args.ylim[1], args.ylim[0])
            fig.tight_layout()

            def _update(k, im=im, title=title, stitch=stitch,
                        fi_idx=fi_idx, comp_name=comp_name, snap_times=snap_times):
                im.set_data(stitch(k, fi_idx))
                title.set_text(
                    f'Wavefield ({comp_name}) | fric={meta["fric_law"]} | t = {float(snap_times[k]):.2f} s')
                return [im, title]

        ani = animation.FuncAnimation(fig, _update, frames=frames, blit=True)

        # Save animation
        print("Rendering animation...")
        if fmt == 'mp4':
            try:
                if shutil.which('ffmpeg'):
                    codec = args.codec
                    if codec == 'auto':
                        codec = 'h264'
                        try:
                            import subprocess
                            encoders = subprocess.check_output(
                                ['ffmpeg', '-encoders'], text=True, stderr=subprocess.DEVNULL)
                            if 'h264_videotoolbox' in encoders:
                                codec = 'h264_videotoolbox'
                            elif 'libx264' in encoders:
                                codec = 'libx264'
                            elif 'libopenh264' in encoders:
                                codec = 'libopenh264'
                        except Exception:
                            pass
                    print(f"Using FFMpeg codec: {codec}")
                    extra_args = ['-pix_fmt', 'yuv420p']
                    if codec in ('libx264', 'h264'):
                        extra_args = ['-preset', args.ffmpeg_preset, *extra_args]
                    writer = animation.FFMpegWriter(
                        fps=args.fps,
                        codec=codec,
                        bitrate=args.bitrate,
                        extra_args=extra_args,
                    )
                    ani.save(out_path, writer=writer, dpi=args.dpi)
                    print(f"Successfully saved animation to: {out_path}")
                else:
                    print("WARNING: ffmpeg not found on the system. Falling back to GIF format.", file=sys.stderr)
                    gif_path = os.path.splitext(out_path)[0] + '.gif'
                    ani.save(gif_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
                    print(f"Successfully saved animation to fallback path: {gif_path}")
            except Exception as e:
                print(f"WARNING: failed to write MP4 (likely missing encoder/ffmpeg): {e}", file=sys.stderr)
                gif_path = os.path.splitext(out_path)[0] + '.gif'
                print(f"Attempting to write GIF instead: {gif_path}")
                ani.save(gif_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
                print(f"Successfully saved animation to fallback path: {gif_path}")
        else:  # gif
            ani.save(out_path, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
            print(f"Successfully saved animation to: {out_path}")

        plt.close(fig)
    print("Done.")

if __name__ == '__main__':
    main()
