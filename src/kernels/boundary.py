"""SAT boundary condition kernels."""

import math

from numba import njit


@njit(cache=True)
def _bc_x_left(D, F, rho, twomulam, mu, hx, r0, mode=2):
    """SAT penalty for the left-domain outer x boundary."""
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    inv_hx = 1.0 / hx

    ny = F.shape[1]
    for j in range(ny):
        if mode != 2:
            vz = F[0, j, 0]
            sxz = F[0, j, 1]
            pz = 0.5 * (zs * vz - sxz)
            qz = 0.5 * (zs * vz + sxz)
            sat_z = pz - r0 * qz
            D[0, j, 0] -= inv_hx * (1.0 / rho) * sat_z
            D[0, j, 1] -= inv_hx * (-mu / zs) * sat_z
            continue

        vx = F[0, j, 0]
        vy = F[0, j, 1]
        sxx = F[0, j, 2]
        sxy = F[0, j, 4]
        px = 0.5 * (zp * vx - sxx)
        qx = 0.5 * (zp * vx + sxx)
        py = 0.5 * (zs * vy - sxy)
        qy = 0.5 * (zs * vy + sxy)
        sat_x = px - r0 * qx
        sat_y = py - r0 * qy
        D[0, j, 0] -= inv_hx * (1.0 / rho) * sat_x
        D[0, j, 1] -= inv_hx * (1.0 / rho) * sat_y
        D[0, j, 2] -= inv_hx * (-twomulam / zp) * sat_x
        D[0, j, 3] -= inv_hx * (-lam / zp) * sat_x
        D[0, j, 4] -= inv_hx * (-mu / zs) * sat_y


@njit(cache=True)
def _bc_x_right(D, F, rho, twomulam, mu, hx, rnx, nx, mode=2):
    """SAT penalty for the right-domain outer x boundary."""
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    inv_hx = 1.0 / hx
    m = nx - 1

    ny = F.shape[1]
    for j in range(ny):
        if mode != 2:
            vz = F[m, j, 0]
            sxz = F[m, j, 1]
            pz = 0.5 * (zs * vz + sxz)
            qz = 0.5 * (zs * vz - sxz)
            sat_z = pz - rnx * qz
            D[m, j, 0] -= inv_hx * (1.0 / rho) * sat_z
            D[m, j, 1] -= inv_hx * (mu / zs) * sat_z
            continue

        vx = F[m, j, 0]
        vy = F[m, j, 1]
        sxx = F[m, j, 2]
        sxy = F[m, j, 4]
        px = 0.5 * (zp * vx + sxx)
        qx = 0.5 * (zp * vx - sxx)
        py = 0.5 * (zs * vy + sxy)
        qy = 0.5 * (zs * vy - sxy)
        sat_x = px - rnx * qx
        sat_y = py - rnx * qy
        D[m, j, 0] -= inv_hx * (1.0 / rho) * sat_x
        D[m, j, 1] -= inv_hx * (1.0 / rho) * sat_y
        D[m, j, 2] -= inv_hx * (twomulam / zp) * sat_x
        D[m, j, 3] -= inv_hx * (lam / zp) * sat_x
        D[m, j, 4] -= inv_hx * (mu / zs) * sat_y


@njit(cache=True)
def _bc_y_bottom(D, F, rho, twomulam, mu, hy, r0y, mode=2):
    """SAT penalty for the bottom y boundary."""
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    inv_hy = 1.0 / hy
    lam = twomulam - 2.0 * mu

    nx = D.shape[0]
    for i in range(nx):
        if mode != 2:
            vz = F[i, 0, 0]
            syz = F[i, 0, 2]
            pz = 0.5 * (zs * vz - syz)
            qz = 0.5 * (zs * vz + syz)
            sat_z = pz - r0y * qz
            D[i, 0, 0] -= inv_hy * (1.0 / rho) * sat_z
            D[i, 0, 2] -= inv_hy * (-mu / zs) * sat_z
            continue

        vx = F[i, 0, 0]
        vy = F[i, 0, 1]
        syy = F[i, 0, 3]
        sxy = F[i, 0, 4]
        px = 0.5 * (zs * vx - sxy)
        qx = 0.5 * (zs * vx + sxy)
        py = 0.5 * (zp * vy - syy)
        qy = 0.5 * (zp * vy + syy)
        sat_x = px - r0y * qx
        sat_y = py - r0y * qy
        D[i, 0, 0] -= inv_hy * (1.0 / rho) * sat_x
        D[i, 0, 1] -= inv_hy * (1.0 / rho) * sat_y
        D[i, 0, 2] -= inv_hy * (-lam / zp) * sat_y
        D[i, 0, 3] -= inv_hy * (-twomulam / zp) * sat_y
        D[i, 0, 4] -= inv_hy * (-mu / zs) * sat_x


@njit(cache=True)
def _bc_y_top(D, F, rho, twomulam, mu, hy, rny, ny, mode=2):
    """SAT penalty for the top y boundary."""
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    inv_hy = 1.0 / hy
    lam = twomulam - 2.0 * mu
    m = ny - 1

    nx = D.shape[0]
    for i in range(nx):
        if mode != 2:
            vz = F[i, m, 0]
            syz = F[i, m, 2]
            pz = 0.5 * (zs * vz + syz)
            qz = 0.5 * (zs * vz - syz)
            sat_z = pz - rny * qz
            D[i, m, 0] -= inv_hy * (1.0 / rho) * sat_z
            D[i, m, 2] -= inv_hy * (mu / zs) * sat_z
            continue

        vx = F[i, m, 0]
        vy = F[i, m, 1]
        syy = F[i, m, 3]
        sxy = F[i, m, 4]
        px = 0.5 * (zs * vx + sxy)
        qx = 0.5 * (zs * vx - sxy)
        py = 0.5 * (zp * vy + syy)
        qy = 0.5 * (zp * vy - syy)
        sat_x = px - rny * qx
        sat_y = py - rny * qy
        D[i, m, 0] -= inv_hy * (1.0 / rho) * sat_x
        D[i, m, 1] -= inv_hy * (1.0 / rho) * sat_y
        D[i, m, 2] -= inv_hy * (lam / zp) * sat_y
        D[i, m, 3] -= inv_hy * (twomulam / zp) * sat_y
        D[i, m, 4] -= inv_hy * (mu / zs) * sat_x
