"""Station parsing and sampling helpers."""

import csv
import math
import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StationSpec:
    names: np.ndarray
    sides: np.ndarray
    x: np.ndarray
    y: np.ndarray
    i: np.ndarray
    j: np.ndarray
    i0: np.ndarray
    j0: np.ndarray
    i1: np.ndarray
    j1: np.ndarray
    wx: np.ndarray
    wy: np.ndarray
    components: np.ndarray
    n_samples: int

    @property
    def n_stations(self):
        return int(self.names.shape[0])


def station_output_enabled(p):
    return p.get('output_mode', 'domain') in (
        'stations',
        'domain_and_stations',
        'subdomain_and_stations',
    )


def domain_output_enabled(p):
    return p.get('output_mode', 'domain') in (
        'domain',
        'domain_and_stations',
        'subdomain',
        'subdomain_and_stations',
    )


def fault_output_enabled(p):
    return p.get('output_mode', 'domain') != 'stations' or bool(p.get('station_include_fault', True))


def station_sample_count(nt, stride):
    return (int(nt) + int(stride) - 1) // int(stride)


def build_station_spec(p, X_l, X_r, Y_r, Y_l=None):
    """Read station CSV and map coordinates to nearest and bilinear indices."""
    if not station_output_enabled(p):
        return None

    path = p['station_file']
    if not os.path.isfile(path):
        raise FileNotFoundError(f"station_file not found: {path}")

    x_l = np.asarray(X_l[:, 0], dtype=np.float64)
    x_r = np.asarray(X_r[:, 0], dtype=np.float64)
    y = np.asarray(Y_r[0, :], dtype=np.float64)
    mapped = p.get('geometry', 'cartesian') == 'curvilinear'

    names = []
    sides = []
    xs = []
    ys = []
    ii = []
    jj = []
    ii1 = []
    jj1 = []
    ii0 = []
    jj0 = []
    wx = []
    wy = []
    components = []

    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        required = {'name', 'side', 'x', 'y'}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"station_file missing columns: {sorted(missing)}")

        for row_idx, row in enumerate(reader, start=2):
            name = str(row.get('name', '')).strip()
            side = str(row.get('side', '')).strip().lower()
            component = str(row.get('component', 'all') or 'all').strip().lower()
            if not name:
                raise ValueError(f"station_file row {row_idx}: empty station name")
            if side not in ('left', 'right'):
                raise ValueError(f"station_file row {row_idx}: side must be left or right")
            if component != 'all':
                raise ValueError(
                    f"station_file row {row_idx}: only component=all is implemented")
            try:
                x_val = float(row['x'])
                y_val = float(row['y'])
            except ValueError as exc:
                raise ValueError(f"station_file row {row_idx}: invalid x/y") from exc

            x_grid = x_l if side == 'left' else x_r
            X_grid = X_l if side == 'left' else X_r
            Y_grid = np.broadcast_to(y, X_grid.shape)
            if mapped:
                Y_grid = Y_r if side == 'right' else Y_l
            if x_val < float(np.min(X_grid)) or x_val > float(np.max(X_grid)):
                raise ValueError(f"station_file row {row_idx}: x={x_val} outside {side} domain")
            if y_val < float(np.min(Y_grid)) or y_val > float(np.max(Y_grid)):
                raise ValueError(f"station_file row {row_idx}: y={y_val} outside domain")

            names.append(name)
            sides.append(0 if side == 'left' else 1)
            xs.append(x_val)
            ys.append(y_val)
            if mapped:
                distance = (X_grid - x_val) ** 2 + (Y_grid - y_val) ** 2
                nearest = np.unravel_index(int(np.argmin(distance)), distance.shape)
                ii.append(int(nearest[0]))
                jj.append(int(nearest[1]))
                i0, i1, j0, j1, x_weight, y_weight = _locate_mapped_cell(
                    X_grid, Y_grid, x_val, y_val)
            else:
                ii.append(int(np.argmin(np.abs(x_grid - x_val))))
                jj.append(int(np.argmin(np.abs(y - y_val))))
                i0, i1, x_weight = _bracket(x_grid, x_val)
                j0, j1, y_weight = _bracket(y, y_val)
            ii0.append(i0)
            jj0.append(j0)
            ii1.append(i1)
            jj1.append(j1)
            wx.append(x_weight)
            wy.append(y_weight)
            components.append(component)

    if not names:
        raise ValueError(f"station_file has no stations: {path}")

    return StationSpec(
        names=np.asarray(names, dtype=object),
        sides=np.asarray(sides, dtype=np.int64),
        x=np.asarray(xs, dtype=np.float64),
        y=np.asarray(ys, dtype=np.float64),
        i=np.asarray(ii, dtype=np.int64),
        j=np.asarray(jj, dtype=np.int64),
        i0=np.asarray(ii0, dtype=np.int64),
        j0=np.asarray(jj0, dtype=np.int64),
        i1=np.asarray(ii1, dtype=np.int64),
        j1=np.asarray(jj1, dtype=np.int64),
        wx=np.asarray(wx, dtype=np.float64),
        wy=np.asarray(wy, dtype=np.float64),
        components=np.asarray(components, dtype=object),
        n_samples=station_sample_count(p['nt'], p['station_stride']),
    )


def _locate_mapped_cell(X, Y, x, y):
    """Locate a point in a bilinear mapped cell and return interpolation weights."""
    best = None
    best_residual = np.inf
    for i in range(X.shape[0] - 1):
        for j in range(X.shape[1] - 1):
            xmin = float(np.min(X[i:i + 2, j:j + 2]))
            xmax = float(np.max(X[i:i + 2, j:j + 2]))
            ymin = float(np.min(Y[i:i + 2, j:j + 2]))
            ymax = float(np.max(Y[i:i + 2, j:j + 2]))
            if x < xmin - 1.0e-12 or x > xmax + 1.0e-12:
                continue
            if y < ymin - 1.0e-12 or y > ymax + 1.0e-12:
                continue
            u, v, residual = _invert_bilinear(
                X[i:i + 2, j:j + 2], Y[i:i + 2, j:j + 2], x, y)
            if residual < best_residual and -1.0e-8 <= u <= 1.0 + 1.0e-8 and (
                    -1.0e-8 <= v <= 1.0 + 1.0e-8):
                best = (i, i + 1, j, j + 1, float(np.clip(u, 0.0, 1.0)),
                        float(np.clip(v, 0.0, 1.0)))
                best_residual = residual
    if best is None:
        raise ValueError(f"station ({x}, {y}) is not inside a mapped grid cell")
    return best


def _invert_bilinear(X, Y, x, y):
    u = 0.5
    v = 0.5
    for _ in range(12):
        weights = np.asarray([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v])
        xv = np.asarray([X[0, 0], X[1, 0], X[0, 1], X[1, 1]])
        yv = np.asarray([Y[0, 0], Y[1, 0], Y[0, 1], Y[1, 1]])
        rx = float(weights @ xv - x)
        ry = float(weights @ yv - y)
        if math.hypot(rx, ry) < 1.0e-12:
            break
        dxdu = (1-v)*(xv[1]-xv[0]) + v*(xv[3]-xv[2])
        dxdv = (1-u)*(xv[2]-xv[0]) + u*(xv[3]-xv[1])
        dydu = (1-v)*(yv[1]-yv[0]) + v*(yv[3]-yv[2])
        dydv = (1-u)*(yv[2]-yv[0]) + u*(yv[3]-yv[1])
        det = dxdu * dydv - dxdv * dydu
        if abs(det) < 1.0e-14:
            break
        u -= (dydv * rx - dxdv * ry) / det
        v -= (-dydu * rx + dxdu * ry) / det
    return u, v, math.hypot(rx, ry)


def sample_stations_nearest(F_l, F_r, station_spec):
    """Return a float32 station frame sampled from the current fields."""
    frame = np.empty((station_spec.n_stations, F_l.shape[2]), dtype=np.float32)
    for idx in range(station_spec.n_stations):
        i = int(station_spec.i[idx])
        j = int(station_spec.j[idx])
        if int(station_spec.sides[idx]) == 0:
            frame[idx, :] = F_l[i, j, :].astype(np.float32)
        else:
            frame[idx, :] = F_r[i, j, :].astype(np.float32)
    return frame


def _bracket(grid, value):
    """Return lower/upper indices and linear weight for a monotonic grid."""
    upper = int(np.searchsorted(grid, value, side='right'))
    if upper <= 0:
        return 0, 0, 0.0
    if upper >= grid.size:
        last = int(grid.size - 1)
        return last, last, 0.0
    lower = upper - 1
    span = float(grid[upper] - grid[lower])
    weight = 0.0 if span == 0.0 else float((value - grid[lower]) / span)
    return lower, upper, weight


def sample_stations_bilinear(F_l, F_r, station_spec):
    """Return a float32 station frame using bilinear spatial interpolation."""
    frame = np.empty((station_spec.n_stations, F_l.shape[2]), dtype=np.float32)
    for idx in range(station_spec.n_stations):
        field = F_l if int(station_spec.sides[idx]) == 0 else F_r
        i0 = int(station_spec.i0[idx])
        j0 = int(station_spec.j0[idx])
        i1 = int(station_spec.i1[idx])
        j1 = int(station_spec.j1[idx])
        wx = float(station_spec.wx[idx])
        wy = float(station_spec.wy[idx])
        value = (
            (1.0 - wx) * (1.0 - wy) * field[i0, j0, :]
            + wx * (1.0 - wy) * field[i1, j0, :]
            + (1.0 - wx) * wy * field[i0, j1, :]
            + wx * wy * field[i1, j1, :]
        )
        frame[idx, :] = value.astype(np.float32)
    return frame


def sample_stations(F_l, F_r, station_spec, interpolation):
    """Sample stations with the requested interpolation method."""
    if interpolation == 'nearest':
        return sample_stations_nearest(F_l, F_r, station_spec)
    if interpolation == 'bilinear':
        return sample_stations_bilinear(F_l, F_r, station_spec)
    raise ValueError(f"unsupported station interpolation: {interpolation}")
