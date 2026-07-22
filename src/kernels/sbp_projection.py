"""SBP interpolation operators for nonconforming y-grids (2:1 ratio).

Mattsson (2010) SBP-stable projection operators for coupling two blocks that
share a physical interface but have different y-grid spacings.

Convention
----------
Fine grid (ny_f nodes, spacing h_f), coarse grid (ny_c nodes, spacing h_c).
The 2:1 constraint requires ny_f = 2*ny_c - 1 (fine has twice the resolution).

Operators
---------
P : shape (ny_f, ny_c)  — prolongation (coarse → fine).
R : shape (ny_c, ny_f)  — restriction (fine → coarse) = H_c^{-1} P^T H_f.

Both are returned as contiguous float64 arrays suitable for passing to Numba.
"""

import numpy as np


def _h11_weights(order: int, n: int, h: float) -> np.ndarray:
    """Return the diagonal of the 1D diagonal-norm SBP mass matrix H."""
    w = np.full(n, h, dtype=np.float64)
    if order == 2:
        w[0] = 0.5 * h
        w[-1] = 0.5 * h
    elif order == 4:
        w[0] = (17.0 / 48.0) * h
        w[1] = (59.0 / 48.0) * h
        w[2] = (43.0 / 48.0) * h
        w[3] = (49.0 / 48.0) * h
        w[-4] = (49.0 / 48.0) * h
        w[-3] = (43.0 / 48.0) * h
        w[-2] = (59.0 / 48.0) * h
        w[-1] = (17.0 / 48.0) * h
    elif order == 6:
        c = [13649, 12013, 2711, 10897, 5765, 7337]
        d = 43200
        for k, ck in enumerate(c):
            w[k] = (ck / d) * h
            w[-1 - k] = (ck / d) * h
    else:
        raise ValueError(f"SBP order {order} not supported for projection operators")
    return w


def build_projection_2to1(order: int, ny_c: int, h_f: float, h_c: float):
    """Build 2:1 SBP prolongation P and restriction R.

    Parameters
    ----------
    order : int
        SBP order (2, 4, or 6).  Determines which H is used for R.
    ny_c : int
        Number of coarse grid points.
    h_f : float
        Fine grid spacing (dy_f = h_f).
    h_c : float
        Coarse grid spacing (dy_c = h_c = 2 * h_f for 2:1).

    Returns
    -------
    P : ndarray, shape (ny_f, ny_c)
    R : ndarray, shape (ny_c, ny_f)
    """
    ny_f = 2 * ny_c - 1
    P = np.zeros((ny_f, ny_c), dtype=np.float64)

    # Endpoint injection: coarse node 0 → fine node 0, coarse node ny_c-1 → fine node ny_f-1
    P[0, 0] = 1.0
    P[ny_f - 1, ny_c - 1] = 1.0

    # Interior coarse nodes: even fine indices coincide with coarse nodes
    for k in range(1, ny_c - 1):
        P[2 * k, k] = 1.0

    # Midpoints: odd fine indices interpolated from adjacent coarse nodes
    # Order-2 interpolation (piecewise linear); higher orders use wider stencils
    if order == 2:
        for k in range(ny_c - 1):
            P[2 * k + 1, k] = 0.5
            P[2 * k + 1, k + 1] = 0.5
    elif order in (4, 6):
        # Interior midpoints use 4th-order stencil; boundary midpoints fall back
        # to linear to preserve end-point injection.
        # Coefficients from Mattsson (2010) Table 1 for 4th-order 2:1 operator:
        # interior: weights [-1/16, 9/16, 9/16, -1/16] applied to 4 coarse nodes
        # The first and last interior midpoints use shorter stencils.
        c_int = np.array([-1.0 / 16.0, 9.0 / 16.0, 9.0 / 16.0, -1.0 / 16.0])

        for k in range(ny_c - 1):
            i_f = 2 * k + 1  # odd fine index (midpoint)
            # Determine available coarse-left (k-1) and coarse-right (k+2)
            k_left1 = k - 1   # second coarse node to the left
            k_right2 = k + 2  # second coarse node to the right
            if order == 4 and k_left1 >= 0 and k_right2 <= ny_c - 1:
                # Full 4th-order stencil
                P[i_f, k_left1] = c_int[0]
                P[i_f, k] = c_int[1]
                P[i_f, k + 1] = c_int[2]
                P[i_f, k_right2] = c_int[3]
            elif order == 6 and k_left1 >= 1 and k_right2 <= ny_c - 2:
                # 6th-order stencil: [-3/256, 25/256, -75/128, 75/128, -25/256, 3/256]
                # Actually use Mattsson 2010 6th-order weights:
                # a = [3/256, -25/256, 75/128, 75/128, -25/256, 3/256] — symmetric
                k_ll = k - 2
                k_rr = k + 3
                if k_ll >= 0 and k_rr <= ny_c - 1:
                    c6 = np.array([3.0 / 256.0, -25.0 / 256.0,
                                   75.0 / 128.0, 75.0 / 128.0,
                                   -25.0 / 256.0, 3.0 / 256.0])
                    P[i_f, k_ll] = c6[0]
                    P[i_f, k_left1] = c6[1]
                    P[i_f, k] = c6[2]
                    P[i_f, k + 1] = c6[3]
                    P[i_f, k_right2] = c6[4]
                    P[i_f, k_rr] = c6[5]
                elif k_left1 >= 0 and k_right2 <= ny_c - 1:
                    P[i_f, k_left1] = c_int[0]
                    P[i_f, k] = c_int[1]
                    P[i_f, k + 1] = c_int[2]
                    P[i_f, k_right2] = c_int[3]
                else:
                    P[i_f, k] = 0.5
                    P[i_f, k + 1] = 0.5
            else:
                # Boundary: piecewise linear fallback
                P[i_f, k] = 0.5
                P[i_f, k + 1] = 0.5
    else:
        raise ValueError(f"SBP order {order} not supported")

    # Restriction R = H_c^{-1} P^T H_f
    H_f = _h11_weights(order, ny_f, h_f)
    H_c = _h11_weights(order, ny_c, h_c)
    R = np.zeros((ny_c, ny_f), dtype=np.float64)
    PtHf = P.T * H_f  # shape (ny_c, ny_f)
    for k in range(ny_c):
        R[k, :] = PtHf[k, :] / H_c[k]

    return np.ascontiguousarray(P), np.ascontiguousarray(R)


def validate_ncf_params(ny_l: int, ny_r: int) -> str | None:
    """Return an error string if the nonconforming y grid is not a 2:1 ratio, else None."""
    if ny_l == ny_r:
        return None  # conforming — fine
    ny_f = max(ny_l, ny_r)
    ny_c = min(ny_l, ny_r)
    if (ny_f - 1) != 2 * (ny_c - 1):
        return (
            f"nonconforming y grids currently require a 2:1 ratio: "
            f"ny_fine = 2*ny_coarse - 1. Got ny_l={ny_l}, ny_r={ny_r}."
        )
    if ny_c < 4:
        return (
            f"nonconforming y coarse block requires at least 4 points; got {ny_c}."
        )
    return None
