"""Output subdomain window helpers."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OutputWindow:
    i_l: slice
    i_r: slice
    j: slice
    x_l: np.ndarray
    x_r: np.ndarray
    y: np.ndarray
    mask_l: np.ndarray
    mask_r: np.ndarray
    enabled: bool

    @property
    def nx_l(self):
        return int(self.x_l.shape[0])

    @property
    def nx_r(self):
        return int(self.x_r.shape[0])

    @property
    def ny(self):
        return int(self.y.shape[0])


def subdomain_output_enabled(p):
    return p.get('output_mode', 'domain') in ('subdomain', 'subdomain_and_stations')


def build_output_window(p, X_l, X_r, Y_r, Y_l=None):
    """Build slices for full-domain or subdomain output."""
    if Y_l is None:
        Y_l = np.broadcast_to(Y_r[0, :], X_l.shape)
    x_l = np.asarray(X_l[:, 0], dtype=np.float64)
    x_r = np.asarray(X_r[:, 0], dtype=np.float64)
    # For nonconforming y grids, use the finer block's y-coordinate for fault output
    if Y_l.shape[1] >= Y_r.shape[1]:
        y = np.asarray(Y_l[0, :], dtype=np.float64)
    else:
        y = np.asarray(Y_r[0, :], dtype=np.float64)

    if not subdomain_output_enabled(p):
        return OutputWindow(
            i_l=slice(0, x_l.shape[0]),
            i_r=slice(0, x_r.shape[0]),
            j=slice(0, y.shape[0]),
            x_l=x_l.copy(),
            x_r=x_r.copy(),
            y=y.copy(),
            mask_l=np.ones(X_l.shape, dtype=bool),
            mask_r=np.ones(X_r.shape, dtype=bool),
            enabled=False,
        )

    xlim = p.get('output_xlim')
    ylim = p.get('output_ylim')
    if xlim is None:
        xmin = min(float(x_l[0]), float(x_r[0]))
        xmax = max(float(x_l[-1]), float(x_r[-1]))
    else:
        xmin, xmax = sorted((float(xlim[0]), float(xlim[1])))
    if ylim is None:
        ymin = float(y[0])
        ymax = float(y[-1])
    else:
        ymin, ymax = sorted((float(ylim[0]), float(ylim[1])))

    physical_l = (X_l >= xmin) & (X_l <= xmax) & (Y_l >= ymin) & (Y_l <= ymax)
    physical_r = (X_r >= xmin) & (X_r <= xmax) & (Y_r >= ymin) & (Y_r <= ymax)
    rows_l, cols_l = np.nonzero(physical_l)
    rows_r, cols_r = np.nonzero(physical_r)
    if rows_l.size == 0:
        raise ValueError("output subdomain selects no left-block grid points")
    if rows_r.size == 0:
        raise ValueError("output subdomain selects no right-block grid points")
    i_l = slice(int(rows_l.min()), int(rows_l.max()) + 1)
    i_r = slice(int(rows_r.min()), int(rows_r.max()) + 1)
    all_cols = np.concatenate((cols_l, cols_r))
    j = slice(int(all_cols.min()), int(all_cols.max()) + 1)

    return OutputWindow(
        i_l=i_l,
        i_r=i_r,
        j=j,
        x_l=x_l[i_l].copy(),
        x_r=x_r[i_r].copy(),
        y=y[j].copy(),
        mask_l=physical_l[i_l, j].copy(),
        mask_r=physical_r[i_r, j].copy(),
        enabled=True,
    )


def annotate_params(p, window):
    """Record output-window metadata on the parameter dictionary."""
    p['output_subdomain_enabled'] = bool(window.enabled)
    p['output_i_l_start'] = int(window.i_l.start)
    p['output_i_l_stop'] = int(window.i_l.stop)
    p['output_i_r_start'] = int(window.i_r.start)
    p['output_i_r_stop'] = int(window.i_r.stop)
    p['output_j_start'] = int(window.j.start)
    p['output_j_stop'] = int(window.j.stop)
    p['output_nx_l'] = window.nx_l
    p['output_nx_r'] = window.nx_r
    p['output_ny'] = window.ny
    return p


def crop_left(F_l, window):
    return F_l[window.i_l, window.j, :]


def crop_right(F_r, window):
    return F_r[window.i_r, window.j, :]


def crop_fault(frame, window):
    return frame[window.j, :]


def _inclusive_slice(values, lo, hi, label):
    mask = (values >= lo) & (values <= hi)
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        raise ValueError(f"{label} selects no grid points")
    return slice(int(idx[0]), int(idx[-1]) + 1)
