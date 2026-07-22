"""Point-source injection kernels."""

import math

from numba import njit


@njit(cache=True)
def _inject_source_2d(D, t, nx, ny,
                      x_min, x0, y0, t_src, T_src, M0,
                      source_moment, dx, dy, source_type_flag):
    """
    Add a point source to a single domain rates array.

    Spatial shape is a 2D Gaussian with width 2*dx by 2*dy. Temporal shape is
    either Gaussian or cosine double-coupled, matching the legacy solver.
    """
    if M0 == 0.0:
        return

    sigma_x = 2.0 * dx
    sigma_y = 2.0 * dy

    inv_sx2 = 1.0 / (2.0 * sigma_x * sigma_x)
    inv_sy2 = 1.0 / (2.0 * sigma_y * sigma_y)
    norm_x = 1.0 / math.sqrt(2.0 * math.pi * sigma_x * sigma_x)
    norm_y = 1.0 / math.sqrt(2.0 * math.pi * sigma_y * sigma_y)

    if source_type_flag == 1:
        f_t = 0.0
        if math.fabs(t - t_src) <= 0.5 * T_src:
            f_t = (1.0 / T_src) * (1.0 + math.cos(2.0 * math.pi * (t - t_src) / T_src))
    else:
        sigma_t = T_src
        f_t = (1.0 / math.sqrt(2.0 * math.pi * sigma_t * sigma_t)
               * math.exp(-((t - t_src) ** 2) / (2.0 * sigma_t * sigma_t)))

    nf = D.shape[2]
    for i in range(nx):
        for j in range(ny):
            x_ij = x_min + i * dx
            y_ij = j * dy
            g = (norm_x * norm_y
                 * math.exp(-((x_ij - x0) ** 2) * inv_sx2)
                 * math.exp(-((y_ij - y0) ** 2) * inv_sy2))
            ft = M0 * g * f_t
            for f in range(nf):
                D[i, j, f] += source_moment[f] * ft


@njit(cache=True)
def _inject_source_interface_2d(D_l, D_r, t, nx, ny,
                                x0, y0, t_src, T_src, M0,
                                source_moment, dx, dy, source_type_flag):
    """Split a source centered on the interface between left and right domains."""
    _inject_source_2d(D_l, t, nx, ny,
                      -(nx - 1) * dx, x0, y0, t_src, T_src, 0.5 * M0,
                      source_moment, dx, dy, source_type_flag)
    _inject_source_2d(D_r, t, nx, ny,
                      0.0, x0, y0, t_src, T_src, 0.5 * M0,
                      source_moment, dx, dy, source_type_flag)
