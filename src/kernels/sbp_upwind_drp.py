"""Williams-Duru 2024 full-spectrum DRP upwind SBP derivative kernels.

This module implements the paired plus/minus DRP-optimized upwind derivative operators.
"""

import numpy as np
from numba import njit

from .sbp_upwind_drp_coefficients import COEFFICIENTS

SUPPORTED_ORDERS = tuple(sorted(COEFFICIENTS))
PLUS = 0
MINUS = 1

_ORDER_TO_INDEX = {order: index for index, order in enumerate(SUPPORTED_ORDERS)}
_MAX_BOUNDARY_ROWS = max(len(data["weights"]) for data in COEFFICIENTS.values())
_MAX_BOUNDARY_WIDTH = max(
    len(coeffs)
    for data in COEFFICIENTS.values()
    for side in ("plus", "minus")
    for boundary in ("left", "right")
    for _, coeffs in data[f"{boundary}_{side}"]
)
_MAX_INTERIOR_WIDTH = max(
    len(data[f"{direction}_{side}"])
    for data in COEFFICIENTS.values()
    for side in ("plus", "minus")
    for direction in ("lower", "upper")
)

_BOUNDARY_COUNTS = np.zeros((len(SUPPORTED_ORDERS), 2, 2), dtype=np.int64)
_BOUNDARY_STARTS = np.zeros(
    (len(SUPPORTED_ORDERS), 2, 2, _MAX_BOUNDARY_ROWS), dtype=np.int64)
_BOUNDARY_WIDTHS = np.zeros(
    (len(SUPPORTED_ORDERS), 2, 2, _MAX_BOUNDARY_ROWS), dtype=np.int64)
_BOUNDARY_COEFFS = np.zeros(
    (len(SUPPORTED_ORDERS), 2, 2, _MAX_BOUNDARY_ROWS, _MAX_BOUNDARY_WIDTH),
    dtype=np.float64,
)
_LOWER_COUNTS = np.zeros((len(SUPPORTED_ORDERS), 2), dtype=np.int64)
_UPPER_COUNTS = np.zeros((len(SUPPORTED_ORDERS), 2), dtype=np.int64)
_LOWER_COEFFS = np.zeros((len(SUPPORTED_ORDERS), 2, _MAX_INTERIOR_WIDTH), dtype=np.float64)
_UPPER_COEFFS = np.zeros((len(SUPPORTED_ORDERS), 2, _MAX_INTERIOR_WIDTH), dtype=np.float64)
_CENTRAL_COEFFS = np.zeros((len(SUPPORTED_ORDERS), 2), dtype=np.float64)
_WEIGHTS = np.ones((len(SUPPORTED_ORDERS), _MAX_BOUNDARY_ROWS), dtype=np.float64)
_WEIGHT_COUNTS = np.zeros(len(SUPPORTED_ORDERS), dtype=np.int64)

for _order, _order_index in _ORDER_TO_INDEX.items():
    _data = COEFFICIENTS[_order]
    _WEIGHT_COUNTS[_order_index] = len(_data["weights"])
    for _i, _value in enumerate(_data["weights"]):
        _WEIGHTS[_order_index, _i] = _value

    for _side_index, _side in enumerate(("plus", "minus")):
        _CENTRAL_COEFFS[_order_index, _side_index] = _data[f"central_{_side}"]
        _LOWER_COUNTS[_order_index, _side_index] = len(_data[f"lower_{_side}"])
        _UPPER_COUNTS[_order_index, _side_index] = len(_data[f"upper_{_side}"])
        for _i, _value in enumerate(_data[f"lower_{_side}"]):
            _LOWER_COEFFS[_order_index, _side_index, _i] = _value
        for _i, _value in enumerate(_data[f"upper_{_side}"]):
            _UPPER_COEFFS[_order_index, _side_index, _i] = _value

        for _boundary_index, _boundary in enumerate(("left", "right")):
            _rows = _data[f"{_boundary}_{_side}"]
            _BOUNDARY_COUNTS[_order_index, _side_index, _boundary_index] = len(_rows)
            for _row_index, (_start, _coeffs) in enumerate(_rows):
                _BOUNDARY_STARTS[
                    _order_index, _side_index, _boundary_index, _row_index] = _start
                _BOUNDARY_WIDTHS[
                    _order_index, _side_index, _boundary_index, _row_index] = len(_coeffs)
                for _coef_index, _coef in enumerate(_coeffs):
                    _BOUNDARY_COEFFS[
                        _order_index, _side_index, _boundary_index,
                        _row_index, _coef_index] = _coef


def _operator(order, side):
    if order not in COEFFICIENTS:
        raise ValueError(f"unsupported upwind DRP-SBP order {order}")
    if side not in ("plus", "minus"):
        raise ValueError(f"unsupported upwind DRP-SBP side '{side}'")

    data = COEFFICIENTS[order]
    return (
        data[f"left_{side}"],
        data[f"right_{side}"],
        data[f"lower_{side}"],
        data[f"central_{side}"],
        data[f"upper_{side}"],
    )


@njit(cache=True)
def _order_index(order):
    if order == 4:
        return 0
    if order == 5:
        return 1
    if order == 6:
        return 2
    if order == 7:
        return 3
    raise ValueError("unsupported upwind DRP-SBP order")


def _validate_grid(npts, nf, spacing, order):
    if spacing <= 0.0:
        raise ValueError("grid spacing must be positive")
    if nf <= 0:
        raise ValueError("nf must be positive")
    if order not in COEFFICIENTS:
        raise ValueError(f"unsupported upwind DRP-SBP order {order}")
    min_pts = 2 * len(COEFFICIENTS[order]["weights"]) + 1
    if npts < min_pts:
        raise ValueError(
            f"upwind DRP-SBP order {order} needs at least {min_pts} grid points")


@njit(cache=True)
def _validate_grid_jit(npts, nf, spacing, order_index):
    if spacing <= 0.0:
        raise ValueError("grid spacing must be positive")
    if nf <= 0:
        raise ValueError("nf must be positive")
    min_pts = 2 * _WEIGHT_COUNTS[order_index] + 1
    if npts < min_pts:
        raise ValueError("grid has too few points for upwind DRP-SBP order")


@njit(cache=True)
def _apply_x_jit(Dxu, u, nx, ny, nf, dx, order, side_index):
    order_index = _order_index(order)
    _validate_grid_jit(nx, nf, dx, order_index)
    inv_dx = 1.0 / dx
    left_count = _BOUNDARY_COUNTS[order_index, side_index, 0]
    right_count = _BOUNDARY_COUNTS[order_index, side_index, 1]
    lower_count = _LOWER_COUNTS[order_index, side_index]
    upper_count = _UPPER_COUNTS[order_index, side_index]
    central = _CENTRAL_COEFFS[order_index, side_index]

    for j in range(ny):
        for k in range(nf):
            for irow in range(left_count):
                acc = 0.0
                offset = _BOUNDARY_STARTS[order_index, side_index, 0, irow] - 1
                width = _BOUNDARY_WIDTHS[order_index, side_index, 0, irow]
                for m in range(width):
                    acc += _BOUNDARY_COEFFS[order_index, side_index, 0, irow, m] * (
                        u[offset + m, j, k])
                Dxu[irow, j, k] = acc * inv_dx

            for irow in range(right_count):
                acc = 0.0
                offset = _BOUNDARY_STARTS[order_index, side_index, 1, irow] - 1
                width = _BOUNDARY_WIDTHS[order_index, side_index, 1, irow]
                for m in range(width):
                    acc += _BOUNDARY_COEFFS[order_index, side_index, 1, irow, m] * (
                        u[nx - 1 - offset - m, j, k])
                Dxu[nx - 1 - irow, j, k] = acc * inv_dx

            for i in range(left_count, nx - right_count):
                acc = central * u[i, j, k]
                for m in range(lower_count):
                    acc += _LOWER_COEFFS[order_index, side_index, m] * u[i - m - 1, j, k]
                for m in range(upper_count):
                    acc += _UPPER_COEFFS[order_index, side_index, m] * u[i + m + 1, j, k]
                Dxu[i, j, k] = acc * inv_dx


@njit(cache=True)
def _apply_y_jit(Dyu, u, nx, ny, nf, dy, order, side_index):
    order_index = _order_index(order)
    _validate_grid_jit(ny, nf, dy, order_index)
    inv_dy = 1.0 / dy
    left_count = _BOUNDARY_COUNTS[order_index, side_index, 0]
    right_count = _BOUNDARY_COUNTS[order_index, side_index, 1]
    lower_count = _LOWER_COUNTS[order_index, side_index]
    upper_count = _UPPER_COUNTS[order_index, side_index]
    central = _CENTRAL_COEFFS[order_index, side_index]

    for i in range(nx):
        for k in range(nf):
            for jrow in range(left_count):
                acc = 0.0
                offset = _BOUNDARY_STARTS[order_index, side_index, 0, jrow] - 1
                width = _BOUNDARY_WIDTHS[order_index, side_index, 0, jrow]
                for m in range(width):
                    acc += _BOUNDARY_COEFFS[order_index, side_index, 0, jrow, m] * (
                        u[i, offset + m, k])
                Dyu[i, jrow, k] = acc * inv_dy

            for jrow in range(right_count):
                acc = 0.0
                offset = _BOUNDARY_STARTS[order_index, side_index, 1, jrow] - 1
                width = _BOUNDARY_WIDTHS[order_index, side_index, 1, jrow]
                for m in range(width):
                    acc += _BOUNDARY_COEFFS[order_index, side_index, 1, jrow, m] * (
                        u[i, ny - 1 - offset - m, k])
                Dyu[i, ny - 1 - jrow, k] = acc * inv_dy

            for j in range(left_count, ny - right_count):
                acc = central * u[i, j, k]
                for m in range(lower_count):
                    acc += _LOWER_COEFFS[order_index, side_index, m] * u[i, j - m - 1, k]
                for m in range(upper_count):
                    acc += _UPPER_COEFFS[order_index, side_index, m] * u[i, j + m + 1, k]
                Dyu[i, j, k] = acc * inv_dy


def sbp_dx_plus_2d(Dxu, u, nx, ny, nf, dx, order):
    """Apply the DRP plus/upwind x-derivative."""
    _apply_x_jit(Dxu, u, nx, ny, nf, dx, order, PLUS)


def sbp_dx_minus_2d(Dxu, u, nx, ny, nf, dx, order):
    """Apply the DRP minus/downwind x-derivative."""
    _apply_x_jit(Dxu, u, nx, ny, nf, dx, order, MINUS)


def sbp_dy_plus_2d(Dyu, u, nx, ny, nf, dy, order):
    """Apply the DRP plus/upwind y-derivative."""
    _apply_y_jit(Dyu, u, nx, ny, nf, dy, order, PLUS)


def sbp_dy_minus_2d(Dyu, u, nx, ny, nf, dy, order):
    """Apply the DRP minus/downwind y-derivative."""
    _apply_y_jit(Dyu, u, nx, ny, nf, dy, order, MINUS)


def h11(order, dx):
    """Return the first diagonal-norm boundary weight."""
    if dx <= 0.0:
        raise ValueError("grid spacing must be positive")
    if order not in COEFFICIENTS:
        raise ValueError(f"unsupported upwind DRP-SBP order {order}")
    return COEFFICIENTS[order]["weights"][0] * dx


@njit(cache=True)
def _h11_jit(order, dx):
    if dx <= 0.0:
        raise ValueError("grid spacing must be positive")
    order_index = _order_index(order)
    return _WEIGHTS[order_index, 0] * dx


def norm_weights(order, npts, spacing):
    """Return the full diagonal SBP norm weights for one grid direction."""
    _validate_grid(npts, 1, spacing, order)
    boundary = COEFFICIENTS[order]["weights"]
    weights = [1.0] * npts
    for i, value in enumerate(boundary):
        weights[i] = value
        weights[npts - 1 - i] = value
    return [value * spacing for value in weights]
