"""Numba-facing finite-difference dispatch helpers."""

from numba import njit, prange

from .constants import FD_CENTRAL_CODE, FD_UPWIND_CODE, FD_UPWIND_DRP_CODE, SBP_DIAGONAL_CODE
from .sbp_central import _h11, sbp_dx_2d, sbp_dy_2d
from .sbp_upwind import MINUS, PLUS, _apply_x_jit, _apply_y_jit
from .sbp_upwind import _h11_jit as upwind_h11
from .sbp_upwind_drp import _apply_x_jit as _apply_x_drp_jit
from .sbp_upwind_drp import _apply_y_jit as _apply_y_drp_jit
from .sbp_upwind_drp import _h11_jit as upwind_drp_h11


@njit(parallel=True, cache=True)
def derivative_x_2d(Dxu, u, nx, ny, nf, dx, order, fd_type_code, sbp_family_code):
    """Dispatch x-derivative by integer FD/SBP codes."""
    for _ in prange(1):
        pass
    if fd_type_code == FD_CENTRAL_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        sbp_dx_2d(Dxu, u, nx, ny, nf, dx, order)
        return
    raise ValueError("finite-difference family is not implemented")


@njit(parallel=True, cache=True)
def derivative_y_2d(Dyu, u, nx, ny, nf, dy, order, fd_type_code, sbp_family_code):
    """Dispatch y-derivative by integer FD/SBP codes."""
    for _ in prange(1):
        pass
    if fd_type_code == FD_CENTRAL_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        sbp_dy_2d(Dyu, u, nx, ny, nf, dy, order)
        return
    raise ValueError("finite-difference family is not implemented")


@njit(cache=True)
def derivative_x_plus_2d(Dxu, u, nx, ny, nf, dx, order, fd_type_code, sbp_family_code):
    """Dispatch paired plus/upwind x-derivative by integer FD/SBP codes."""
    if fd_type_code == FD_UPWIND_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        _apply_x_jit(Dxu, u, nx, ny, nf, dx, order, PLUS)
        return
    if fd_type_code == FD_UPWIND_DRP_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        _apply_x_drp_jit(Dxu, u, nx, ny, nf, dx, order, PLUS)
        return
    raise ValueError("paired plus derivative is only implemented for upwind SBP families")


@njit(cache=True)
def derivative_x_minus_2d(Dxu, u, nx, ny, nf, dx, order, fd_type_code, sbp_family_code):
    """Dispatch paired minus/downwind x-derivative by integer FD/SBP codes."""
    if fd_type_code == FD_UPWIND_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        _apply_x_jit(Dxu, u, nx, ny, nf, dx, order, MINUS)
        return
    if fd_type_code == FD_UPWIND_DRP_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        _apply_x_drp_jit(Dxu, u, nx, ny, nf, dx, order, MINUS)
        return
    raise ValueError("paired minus derivative is only implemented for upwind SBP families")


@njit(cache=True)
def derivative_y_plus_2d(Dyu, u, nx, ny, nf, dy, order, fd_type_code, sbp_family_code):
    """Dispatch paired plus/upwind y-derivative by integer FD/SBP codes."""
    if fd_type_code == FD_UPWIND_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        _apply_y_jit(Dyu, u, nx, ny, nf, dy, order, PLUS)
        return
    if fd_type_code == FD_UPWIND_DRP_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        _apply_y_drp_jit(Dyu, u, nx, ny, nf, dy, order, PLUS)
        return
    raise ValueError("paired plus derivative is only implemented for upwind SBP families")


@njit(cache=True)
def derivative_y_minus_2d(Dyu, u, nx, ny, nf, dy, order, fd_type_code, sbp_family_code):
    """Dispatch paired minus/downwind y-derivative by integer FD/SBP codes."""
    if fd_type_code == FD_UPWIND_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        _apply_y_jit(Dyu, u, nx, ny, nf, dy, order, MINUS)
        return
    if fd_type_code == FD_UPWIND_DRP_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        _apply_y_drp_jit(Dyu, u, nx, ny, nf, dy, order, MINUS)
        return
    raise ValueError("paired minus derivative is only implemented for upwind SBP families")


@njit(cache=True)
def boundary_weight_2d(order, spacing, fd_type_code, sbp_family_code):
    """Return the SBP boundary norm weight by integer FD/SBP codes."""
    if fd_type_code == FD_CENTRAL_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        return _h11(order, spacing)
    if fd_type_code == FD_UPWIND_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        return upwind_h11(order, spacing)
    if fd_type_code == FD_UPWIND_DRP_CODE and sbp_family_code == SBP_DIAGONAL_CODE:
        return upwind_drp_h11(order, spacing)
    raise ValueError("finite-difference family is not implemented")
