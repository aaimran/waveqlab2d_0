"""Curvilinear two-block geometry construction and validation."""

import csv
import hashlib
import os
from dataclasses import dataclass

import numpy as np

import fd_2d as FD
from kernels.fd_dispatch import (
    derivative_x_2d,
    derivative_x_minus_2d,
    derivative_x_plus_2d,
    derivative_y_2d,
    derivative_y_minus_2d,
    derivative_y_plus_2d,
)


@dataclass(frozen=True)
class GeometryGrid:
    kind: str
    X_l: np.ndarray
    Y_l: np.ndarray
    X_r: np.ndarray
    Y_r: np.ndarray
    J_l: np.ndarray
    J_r: np.ndarray
    x_xi_l: np.ndarray
    x_eta_l: np.ndarray
    y_xi_l: np.ndarray
    y_eta_l: np.ndarray
    x_xi_r: np.ndarray
    x_eta_r: np.ndarray
    y_xi_r: np.ndarray
    y_eta_r: np.ndarray
    fault_x: np.ndarray
    fault_y: np.ndarray
    fault_s: np.ndarray
    fault_nx: np.ndarray
    fault_ny: np.ndarray
    fault_tx: np.ndarray
    fault_ty: np.ndarray
    surface_x_l: np.ndarray
    surface_y_l: np.ndarray
    surface_x_r: np.ndarray
    surface_y_r: np.ndarray
    surface_nx_l: np.ndarray
    surface_ny_l: np.ndarray
    surface_nx_r: np.ndarray
    surface_ny_r: np.ndarray
    min_jacobian: float
    min_jacobian_ratio: float
    max_aspect_ratio: float
    max_skew_deg: float
    pml_cartesian_error: float


def build_geometry(p):
    """Build Cartesian or body-fitted two-block coordinates and metrics."""
    if p.get('geometry', 'cartesian') == 'cartesian':
        return _build_cartesian(p)

    surface = _surface_function(p)
    fault_top_x = float(p.get('fault_surface_x', 0.0))
    fault_top_y = float(surface(np.asarray([fault_top_x]))[0])
    fault_y = np.linspace(fault_top_y, float(p['y_length']), int(p['ny']))
    fault_x = _fault_x(p, fault_y, fault_top_y)
    if abs(float(fault_x[0]) - fault_top_x) > float(
            p['geometry_intersection_tolerance']):
        raise ValueError(
            "fault and surface do not intersect at fault_surface_x within "
            "geometry_intersection_tolerance")
    fault_x[0] = fault_top_x

    left_outer_x = -float(p['x_left_length'])
    right_outer_x = float(p['x_right_length'])
    if np.any(fault_x <= left_outer_x) or np.any(fault_x >= right_outer_x):
        raise ValueError("fault geometry must remain strictly inside the outer x boundaries")

    X_l, Y_l = _coons_block(
        int(p['nx_left']), int(p['ny']),
        left_outer_x, fault_x, fault_y, surface, left=True)
    X_r, Y_r = _coons_block(
        int(p['nx_right']), int(p['ny']),
        right_outer_x, fault_x, fault_y, surface, left=False)
    if (
            p.get('absorbing_method') == 'pml'
            and p.get('topography_taper_to_pml', True)):
        X_l, Y_l = _taper_block_to_cartesian_pml(X_l, Y_l, p, left=True)
        X_r, Y_r = _taper_block_to_cartesian_pml(X_r, Y_r, p, left=False)

    metrics_l = _metrics(X_l, Y_l, p)
    metrics_r = _metrics(X_r, Y_r, p)
    _validate_shared_fault(X_l, Y_l, X_r, Y_r)

    fault_x = X_l[-1, :].copy()
    fault_y = Y_l[-1, :].copy()
    fault_tx, fault_ty, fault_nx, fault_ny, fault_s = _curve_frame(
        fault_x, fault_y, normal_orientation='right')
    surface_x_l = X_l[:, 0].copy()
    surface_y_l = Y_l[:, 0].copy()
    surface_x_r = X_r[:, 0].copy()
    surface_y_r = Y_r[:, 0].copy()
    _, _, surface_nx_l, surface_ny_l, _ = _curve_frame(
        surface_x_l, surface_y_l, normal_orientation='surface')
    _, _, surface_nx_r, surface_ny_r, _ = _curve_frame(
        surface_x_r, surface_y_r, normal_orientation='surface')

    min_j = min(float(np.min(metrics_l[0])), float(np.min(metrics_r[0])))
    max_j = max(float(np.max(metrics_l[0])), float(np.max(metrics_r[0])))
    min_ratio = min_j / max(max_j, np.finfo(np.float64).tiny)
    max_aspect = max(_max_aspect(X_l, Y_l), _max_aspect(X_r, Y_r))
    max_skew = max(_max_skew(X_l, Y_l), _max_skew(X_r, Y_r))
    pml_error = _pml_cartesian_error(X_l, Y_l, X_r, Y_r, p)

    if min_j <= 0.0:
        raise ValueError(f"curvilinear geometry has non-positive Jacobian: {min_j}")
    if min_ratio < float(p['geometry_min_jacobian_ratio']):
        raise ValueError(
            f"geometry minimum Jacobian ratio {min_ratio:.6g} is below "
            f"geometry_min_jacobian_ratio={p['geometry_min_jacobian_ratio']}")
    if max_aspect > float(p['geometry_max_aspect_ratio']):
        raise ValueError(
            f"geometry maximum aspect ratio {max_aspect:.6g} exceeds "
            f"geometry_max_aspect_ratio={p['geometry_max_aspect_ratio']}")
    if max_skew > float(p['geometry_max_skew_deg']):
        raise ValueError(
            f"geometry maximum skew {max_skew:.6g} degrees exceeds "
            f"geometry_max_skew_deg={p['geometry_max_skew_deg']}")
    if (
            p.get('absorbing_method') == 'pml'
            and p.get('require_cartesian_pml', True)
            and pml_error > 1.0e-12):
        raise ValueError(
            f"curvilinear PML strips are not Cartesian; maximum coordinate "
            f"error is {pml_error:.6g}")

    return GeometryGrid(
        'curvilinear',
        X_l, Y_l, X_r, Y_r,
        metrics_l[0], metrics_r[0],
        metrics_l[1], metrics_l[2], metrics_l[3], metrics_l[4],
        metrics_r[1], metrics_r[2], metrics_r[3], metrics_r[4],
        fault_x, fault_y, fault_s, fault_nx, fault_ny, fault_tx, fault_ty,
        surface_x_l, surface_y_l, surface_x_r, surface_y_r,
        surface_nx_l, surface_ny_l, surface_nx_r, surface_ny_r,
        min_j, min_ratio, max_aspect, max_skew, pml_error)


def annotate_params(p, geometry):
    """Record geometry quality, file hashes, and a conservative mapped CFL."""
    p['geometry_min_jacobian'] = geometry.min_jacobian
    p['geometry_min_jacobian_ratio_actual'] = geometry.min_jacobian_ratio
    p['geometry_max_aspect_ratio_actual'] = geometry.max_aspect_ratio
    p['geometry_max_skew_deg_actual'] = geometry.max_skew_deg
    p['geometry_pml_cartesian_error'] = geometry.pml_cartesian_error
    p['surface_file_hash'] = _file_hash(p.get('surface_file'))
    p['fault_file_hash'] = _file_hash(p.get('fault_file'))
    if geometry.kind == 'curvilinear':
        cmax = float(p['cp'])
        spectral = max(
            _metric_spectral_bound(
                geometry.J_l, geometry.x_xi_l, geometry.x_eta_l,
                geometry.y_xi_l, geometry.y_eta_l, int(p['nx_left']), int(p['ny'])),
            _metric_spectral_bound(
                geometry.J_r, geometry.x_xi_r, geometry.x_eta_r,
                geometry.y_xi_r, geometry.y_eta_r, int(p['nx_right']), int(p['ny'])),
        )
        p['geometry_metric_wave_speed_factor'] = cmax * spectral
        p['geometry_dt_limit'] = float(p['cfl']) / max(
            p['geometry_metric_wave_speed_factor'], np.finfo(np.float64).tiny)
        if 'dt' not in p.get('_user_keys', ()):
            p['dt'] = min(float(p['dt']), float(p['geometry_dt_limit']))
            p['nt'] = max(1, int(round(float(p['tend']) / float(p['dt']))))
    else:
        p['geometry_metric_wave_speed_factor'] = 0.0
        p['geometry_dt_limit'] = float(p['dt'])
    return p


def write_geometry_report(path, p, geometry):
    """Write a compact geometry quality report."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write("# Geometry Report\n\n")
        f.write(f"- Geometry: `{geometry.kind}`\n")
        f.write(f"- Surface: `{p['surface_geometry']}`\n")
        f.write(f"- Fault: `{p['fault_geometry']}`\n")
        f.write(f"- Left grid: `{geometry.X_l.shape[0]} x {geometry.X_l.shape[1]}`\n")
        f.write(f"- Right grid: `{geometry.X_r.shape[0]} x {geometry.X_r.shape[1]}`\n")
        f.write(f"- Minimum Jacobian: `{geometry.min_jacobian:.8g}`\n")
        f.write(f"- Minimum Jacobian ratio: `{geometry.min_jacobian_ratio:.8g}`\n")
        f.write(f"- Maximum aspect ratio: `{geometry.max_aspect_ratio:.8g}`\n")
        f.write(f"- Maximum skew: `{geometry.max_skew_deg:.8g} deg`\n")
        f.write(f"- PML Cartesian-strip error: `{geometry.pml_cartesian_error:.8g}`\n")
        f.write(f"- Geometry dt limit: `{p['geometry_dt_limit']:.8g} s`\n")
        f.write(f"- Surface file hash: `{p['surface_file_hash']}`\n")
        f.write(f"- Fault file hash: `{p['fault_file_hash']}`\n")


def _build_cartesian(p):
    nx_l = int(p['nx_left'])
    nx_r = int(p['nx_right'])
    ny = int(p['ny'])
    x_l = np.linspace(-float(p['x_left_length']), 0.0, nx_l)
    x_r = np.linspace(0.0, float(p['x_right_length']), nx_r)
    y = np.linspace(0.0, float(p['y_length']), ny)
    X_l, Y_l = np.meshgrid(x_l, y, indexing='ij')
    X_r, Y_r = np.meshgrid(x_r, y, indexing='ij')
    ml = _metrics(X_l, Y_l, p)
    mr = _metrics(X_r, Y_r, p)
    fault_x = np.zeros(ny)
    fault_y = y.copy()
    fault_tx = np.zeros(ny)
    fault_ty = np.ones(ny)
    fault_nx = np.ones(ny)
    fault_ny = np.zeros(ny)
    fault_s = y.copy()
    zeros_l = np.zeros(nx_l)
    minus_ones_l = -np.ones(nx_l)
    zeros_r = np.zeros(nx_r)
    minus_ones_r = -np.ones(nx_r)
    return GeometryGrid(
        'cartesian', X_l, Y_l, X_r, Y_r,
        ml[0], mr[0], ml[1], ml[2], ml[3], ml[4],
        mr[1], mr[2], mr[3], mr[4],
        fault_x, fault_y, fault_s, fault_nx, fault_ny, fault_tx, fault_ty,
        x_l.copy(), zeros_l.copy(), x_r.copy(), zeros_r.copy(),
        zeros_l.copy(), minus_ones_l, zeros_r.copy(), minus_ones_r,
        min(float(np.min(ml[0])), float(np.min(mr[0]))), 1.0, 1.0, 0.0, 0.0)


def _taper_block_to_cartesian_pml(X, Y, p, left):
    """Blend mapped displacement to zero before active Cartesian PML strips."""
    nx, ny = X.shape
    x0 = (
        np.linspace(-float(p['x_left_length']), 0.0, nx)
        if left else np.linspace(0.0, float(p['x_right_length']), nx)
    )
    y0 = np.linspace(0.0, float(p['y_length']), ny)
    X0, Y0 = np.meshgrid(x0, y0, indexing='ij')
    wx = np.ones(nx, dtype=np.float64)
    wy = np.ones(ny, dtype=np.float64)
    width = int(p['pml_width'])
    taper = int(p['topography_taper_width'])

    if left and p.get('pml_x_left', False):
        wx *= _edge_taper(nx, width, taper, reverse=False)
    if (not left) and p.get('pml_x_right', False):
        wx *= _edge_taper(nx, width, taper, reverse=True)
    if p.get('pml_y_surface', False):
        wy *= _edge_taper(ny, width, taper, reverse=False)
    if p.get('pml_y_depth', False):
        wy *= _edge_taper(ny, width, taper, reverse=True)

    blend = wx[:, None] * wy[None, :]
    return (
        np.ascontiguousarray(X0 + blend * (X - X0)),
        np.ascontiguousarray(Y0 + blend * (Y - Y0)),
    )


def _edge_taper(size, pml_width, taper_width, reverse):
    weight = np.ones(size, dtype=np.float64)
    stop = min(max(int(pml_width), 0), size)
    weight[:stop] = 0.0
    available = max(size - stop, 0)
    transition = min(max(int(taper_width), 0), available)
    if transition:
        phase = np.arange(1, transition + 1, dtype=np.float64) / (transition + 1)
        weight[stop:stop + transition] = phase * phase * (3.0 - 2.0 * phase)
    if reverse:
        weight = weight[::-1].copy()
    return weight


def _pml_cartesian_error(X_l, Y_l, X_r, Y_r, p):
    if p.get('absorbing_method') != 'pml':
        return 0.0
    width = int(p['pml_width'])
    if width <= 0:
        return 0.0
    errors = []
    for X, Y, left in ((X_l, Y_l, True), (X_r, Y_r, False)):
        x0 = (
            np.linspace(-float(p['x_left_length']), 0.0, X.shape[0])
            if left else np.linspace(0.0, float(p['x_right_length']), X.shape[0])
        )
        y0 = np.linspace(0.0, float(p['y_length']), X.shape[1])
        X0, Y0 = np.meshgrid(x0, y0, indexing='ij')
        mask = np.zeros(X.shape, dtype=bool)
        if left and p.get('pml_x_left', False):
            mask[:width, :] = True
        if (not left) and p.get('pml_x_right', False):
            mask[-width:, :] = True
        if p.get('pml_y_surface', False):
            mask[:, :width] = True
        if p.get('pml_y_depth', False):
            mask[:, -width:] = True
        if np.any(mask):
            errors.append(float(np.max(np.abs(X[mask] - X0[mask]))))
            errors.append(float(np.max(np.abs(Y[mask] - Y0[mask]))))
    return max(errors, default=0.0)


def _coons_block(nx, ny, outer_x, fault_x, fault_y, surface, left):
    xi = np.linspace(0.0, 1.0, nx)
    eta = np.linspace(0.0, 1.0, ny)
    fault_top_x = float(fault_x[0])
    if left:
        surface_x = outer_x + xi * (fault_top_x - outer_x)
        depth_x = outer_x + xi * (float(fault_x[-1]) - outer_x)
        side0_x = np.full(ny, outer_x)
        side1_x = fault_x
    else:
        surface_x = fault_top_x + xi * (outer_x - fault_top_x)
        depth_x = float(fault_x[-1]) + xi * (outer_x - float(fault_x[-1]))
        side0_x = fault_x
        side1_x = np.full(ny, outer_x)
    surface_y = surface(surface_x)
    depth_y = np.full(nx, float(fault_y[-1]))
    outer_top_y = float(surface(np.asarray([outer_x]))[0])
    outer_y = outer_top_y + eta * (float(fault_y[-1]) - outer_top_y)
    if left:
        side0_y = outer_y
        side1_y = fault_y
    else:
        side0_y = fault_y
        side1_y = outer_y
    return _coons_patch(
        side0_x, side0_y, side1_x, side1_y,
        surface_x, surface_y, depth_x, depth_y)


def _coons_patch(x0, y0, x1, y1, xs, ys, xd, yd):
    nx = len(xs)
    ny = len(x0)
    xi = np.linspace(0.0, 1.0, nx)[:, None]
    eta = np.linspace(0.0, 1.0, ny)[None, :]
    c00 = np.asarray([xs[0], ys[0]])
    c10 = np.asarray([xs[-1], ys[-1]])
    c01 = np.asarray([xd[0], yd[0]])
    c11 = np.asarray([xd[-1], yd[-1]])
    bilinear_x = (
        (1-xi)*(1-eta)*c00[0] + xi*(1-eta)*c10[0]
        + (1-xi)*eta*c01[0] + xi*eta*c11[0])
    bilinear_y = (
        (1-xi)*(1-eta)*c00[1] + xi*(1-eta)*c10[1]
        + (1-xi)*eta*c01[1] + xi*eta*c11[1])
    X = (
        (1-xi)*x0[None, :] + xi*x1[None, :]
        + (1-eta)*xs[:, None] + eta*xd[:, None] - bilinear_x)
    Y = (
        (1-xi)*y0[None, :] + xi*y1[None, :]
        + (1-eta)*ys[:, None] + eta*yd[:, None] - bilinear_y)
    return np.ascontiguousarray(X), np.ascontiguousarray(Y)


def _metrics(X, Y, p):
    dxi = 1.0 / max(X.shape[0] - 1, 1)
    deta = 1.0 / max(X.shape[1] - 1, 1)
    coordinates = np.empty((X.shape[0], X.shape[1], 2), dtype=np.float64)
    coordinates[:, :, 0] = X
    coordinates[:, :, 1] = Y
    xi_derivative = np.empty_like(coordinates)
    eta_derivative = np.empty_like(coordinates)
    fd_type = str(p['fd_type'])
    fd_code = int(p['fd_type_code'])
    sbp_code = int(p['sbp_family_code'])
    order = int(p['fd_order'])
    if fd_type == FD.FD_CENTRAL:
        derivative_x_2d(
            xi_derivative, coordinates, X.shape[0], X.shape[1], 2, dxi,
            order, fd_code, sbp_code)
        derivative_y_2d(
            eta_derivative, coordinates, X.shape[0], X.shape[1], 2, deta,
            order, fd_code, sbp_code)
    else:
        plus = np.empty_like(coordinates)
        minus = np.empty_like(coordinates)
        derivative_x_plus_2d(
            plus, coordinates, X.shape[0], X.shape[1], 2, dxi,
            order, fd_code, sbp_code)
        derivative_x_minus_2d(
            minus, coordinates, X.shape[0], X.shape[1], 2, dxi,
            order, fd_code, sbp_code)
        xi_derivative[:, :, :] = 0.5 * (plus + minus)
        derivative_y_plus_2d(
            plus, coordinates, X.shape[0], X.shape[1], 2, deta,
            order, fd_code, sbp_code)
        derivative_y_minus_2d(
            minus, coordinates, X.shape[0], X.shape[1], 2, deta,
            order, fd_code, sbp_code)
        eta_derivative[:, :, :] = 0.5 * (plus + minus)
    x_xi = xi_derivative[:, :, 0]
    y_xi = xi_derivative[:, :, 1]
    x_eta = eta_derivative[:, :, 0]
    y_eta = eta_derivative[:, :, 1]
    J = x_xi * y_eta - x_eta * y_xi
    return tuple(np.ascontiguousarray(v) for v in (J, x_xi, x_eta, y_xi, y_eta))


def _surface_function(p):
    kind = p['surface_geometry']
    if kind == 'flat':
        return lambda x: np.zeros_like(np.asarray(x, dtype=np.float64))
    if kind == 'file':
        x, y = _read_curve(
            p['surface_file'], 'x', 'y_surface', p['geometry_file_units'])
        return lambda values: _interp_checked(values, x, y, 'surface')
    shape = p['surface_shape']
    amplitude = float(p['surface_amplitude'])
    center = float(p['surface_center_x'])
    half_width = float(p['surface_half_width'])
    wavelength = float(p['surface_wavelength'])
    if shape == 'cosine_hill':
        def cosine_hill(values):
            values = np.asarray(values, dtype=np.float64)
            z = (values - center) / max(half_width, np.finfo(np.float64).tiny)
            result = np.zeros_like(values)
            mask = np.abs(z) <= 1.0
            result[mask] = -0.5 * amplitude * (1.0 + np.cos(np.pi * z[mask]))
            return result
        return cosine_hill
    return lambda values: amplitude * np.sin(
        2.0 * np.pi * (np.asarray(values, dtype=np.float64) - center) / wavelength)


def _fault_x(p, y, top_y):
    kind = p['fault_geometry']
    surface_x = float(p['fault_surface_x'])
    if kind == 'vertical':
        return np.full_like(y, surface_x)
    if kind == 'file':
        fy, fx = _read_curve(
            p['fault_file'], 'y', 'x_fault', p['geometry_file_units'])
        return _interp_checked(y, fy, fx, 'fault')
    if kind == 'planar':
        dip = np.deg2rad(float(p['fault_dip_deg']))
        tangent_x = np.cos(dip)
        tangent_y = np.sin(dip)
        if abs(tangent_y) < 1.0e-12:
            raise ValueError("fault_dip_deg must not produce a horizontal fault")
        return surface_x + (y - top_y) * tangent_x / tangent_y
    amplitude = float(p['fault_amplitude'])
    wavelength = float(p['fault_wavelength'])
    return surface_x + amplitude * np.sin(2.0 * np.pi * (y - top_y) / wavelength)


def _read_curve(path, first, second, units):
    if not path or str(path).lower() == 'none' or not os.path.isfile(path):
        raise ValueError(f"geometry file not found: {path}")
    a = []
    b = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if first not in (reader.fieldnames or ()) or second not in (reader.fieldnames or ()):
            raise ValueError(f"{path} must contain columns {first},{second}")
        for row in reader:
            a.append(float(row[first]))
            b.append(float(row[second]))
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"{path} must contain at least two finite points")
    if np.any(np.diff(a) <= 0.0):
        raise ValueError(f"{path} column {first} must be strictly increasing")
    if units == 'm':
        a *= 1.0e-3
        b *= 1.0e-3
    return a, b


def _interp_checked(values, source_x, source_y, label):
    values = np.asarray(values, dtype=np.float64)
    tol = 1.0e-12
    if np.min(values) < source_x[0] - tol or np.max(values) > source_x[-1] + tol:
        raise ValueError(f"{label} file does not cover requested coordinate range")
    return np.interp(values, source_x, source_y)


def _curve_frame(x, y, normal_orientation):
    dx = np.gradient(x)
    dy = np.gradient(y)
    scale = np.hypot(dx, dy)
    if np.any(scale <= 0.0):
        raise ValueError("geometry curve contains a zero-length tangent")
    tx = dx / scale
    ty = dy / scale
    if normal_orientation == 'right':
        nx = ty
        ny = -tx
    else:
        nx = ty
        ny = -tx
        flip = ny > 0.0
        nx[flip] *= -1.0
        ny[flip] *= -1.0
    ds = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate(([0.0], np.cumsum(ds)))
    return tx, ty, nx, ny, s


def _validate_shared_fault(X_l, Y_l, X_r, Y_r):
    if not np.allclose(X_l[-1, :], X_r[0, :], atol=1.0e-12, rtol=1.0e-12):
        raise ValueError("left/right fault x coordinates are not conforming")
    if not np.allclose(Y_l[-1, :], Y_r[0, :], atol=1.0e-12, rtol=1.0e-12):
        raise ValueError("left/right fault y coordinates are not conforming")


def _max_aspect(X, Y):
    ex = np.hypot(np.diff(X, axis=0), np.diff(Y, axis=0))
    ey = np.hypot(np.diff(X, axis=1), np.diff(Y, axis=1))
    minimum = min(float(np.min(ex)), float(np.min(ey)))
    maximum = max(float(np.max(ex)), float(np.max(ey)))
    return maximum / max(minimum, np.finfo(np.float64).tiny)


def _max_skew(X, Y):
    ex = np.stack((np.diff(X, axis=0)[:, :-1], np.diff(Y, axis=0)[:, :-1]), axis=-1)
    ey = np.stack((np.diff(X, axis=1)[:-1, :], np.diff(Y, axis=1)[:-1, :]), axis=-1)
    dot = np.sum(ex * ey, axis=-1)
    denom = np.linalg.norm(ex, axis=-1) * np.linalg.norm(ey, axis=-1)
    angle = np.degrees(np.arccos(np.clip(dot / np.maximum(denom, 1.0e-30), -1.0, 1.0)))
    return float(np.max(np.abs(angle - 90.0)))


def _metric_spectral_bound(J, x_xi, x_eta, y_xi, y_eta, nx, ny):
    dxi = 1.0 / max(nx - 1, 1)
    deta = 1.0 / max(ny - 1, 1)
    grad_xi = np.hypot(y_eta / J, x_eta / J)
    grad_eta = np.hypot(y_xi / J, x_xi / J)
    return float(np.max(grad_xi / dxi + grad_eta / deta))


def _file_hash(path):
    if not path or str(path).lower() == 'none' or not os.path.isfile(path):
        return 'none'
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()[:16]
