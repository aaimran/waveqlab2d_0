import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import kernels
from kernels import rates, sbp_upwind_drp


def _linear_field(nx, ny, nf, dx, dy):
    u = np.empty((nx, ny, nf), dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            for k in range(nf):
                u[i, j, k] = 1.5 * i * dx - 2.0 * j * dy + 0.25 * k
    return u


def _matrix(order, side, npts):
    data = sbp_upwind_drp.COEFFICIENTS[order]
    matrix = np.zeros((npts, npts), dtype=np.float64)

    for irow, (start, coeffs) in enumerate(data[f'left_{side}']):
        offset = start - 1
        for m, coef in enumerate(coeffs):
            matrix[irow, offset + m] = coef

    for irow, (start, coeffs) in enumerate(data[f'right_{side}']):
        offset = start - 1
        for m, coef in enumerate(coeffs):
            matrix[npts - 1 - irow, npts - 1 - offset - m] = coef

    lower = data[f'lower_{side}']
    central = data[f'central_{side}']
    upper = data[f'upper_{side}']
    nleft = len(data[f'left_{side}'])
    nright = len(data[f'right_{side}'])
    for i in range(nleft, npts - nright):
        matrix[i, i] = central
        for m, coef in enumerate(lower):
            matrix[i, i - m - 1] = coef
        for m, coef in enumerate(upper):
            matrix[i, i + m + 1] = coef

    return matrix


class SbpUpwindDrpTests(unittest.TestCase):
    def test_upwind_drp_derivatives_preserve_constant_field(self):
        u = np.full((19, 19, 3), 7.25, dtype=np.float64)
        for order in sbp_upwind_drp.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                for fn in (
                    sbp_upwind_drp.sbp_dx_plus_2d,
                    sbp_upwind_drp.sbp_dx_minus_2d,
                    sbp_upwind_drp.sbp_dy_plus_2d,
                    sbp_upwind_drp.sbp_dy_minus_2d,
                ):
                    out = np.empty_like(u)
                    fn(out, u, 19, 19, 3, 0.1, order)
                    np.testing.assert_allclose(out, 0.0, atol=1.0e-12, rtol=0.0)

    def test_upwind_drp_derivatives_differentiate_linear_field_exactly(self):
        dx = 0.1
        dy = 0.2
        for order in sbp_upwind_drp.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                npts = 2 * len(sbp_upwind_drp.COEFFICIENTS[order]['weights']) + 5
                u = _linear_field(npts, npts, 2, dx, dy)

                for fn in (sbp_upwind_drp.sbp_dx_plus_2d, sbp_upwind_drp.sbp_dx_minus_2d):
                    out = np.empty_like(u)
                    fn(out, u, npts, npts, 2, dx, order)
                    np.testing.assert_allclose(out, 1.5, atol=1.0e-12, rtol=0.0)

                for fn in (sbp_upwind_drp.sbp_dy_plus_2d, sbp_upwind_drp.sbp_dy_minus_2d):
                    out = np.empty_like(u)
                    fn(out, u, npts, npts, 2, dy, order)
                    np.testing.assert_allclose(out, -2.0, atol=1.0e-12, rtol=0.0)

        self.assertTrue(sbp_upwind_drp._apply_x_jit.signatures)
        self.assertTrue(sbp_upwind_drp._apply_y_jit.signatures)

    def test_upwind_drp_pair_satisfies_sbp_identity(self):
        for order in sbp_upwind_drp.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                npts = 2 * len(sbp_upwind_drp.COEFFICIENTS[order]['weights']) + 7
                dp = _matrix(order, 'plus', npts)
                dm = _matrix(order, 'minus', npts)
                weights = np.array(sbp_upwind_drp.norm_weights(order, npts, 1.0))
                h = np.diag(weights)

                boundary = np.zeros((npts, npts), dtype=np.float64)
                boundary[0, 0] = -1.0
                boundary[-1, -1] = 1.0

                np.testing.assert_allclose(
                    h @ dp + dm.T @ h, boundary, atol=1.0e-12, rtol=0.0)

    def test_upwind_drp_dissipation_matrix_is_negative_semidefinite(self):
        for order in sbp_upwind_drp.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                npts = 2 * len(sbp_upwind_drp.COEFFICIENTS[order]['weights']) + 7
                dp = _matrix(order, 'plus', npts)
                dm = _matrix(order, 'minus', npts)
                weights = np.array(sbp_upwind_drp.norm_weights(order, npts, 1.0))
                dissipation = np.diag(weights) @ (dp - dm)

                np.testing.assert_allclose(
                    dissipation, dissipation.T, atol=1.0e-12, rtol=0.0)
                self.assertLessEqual(np.linalg.eigvalsh(dissipation).max(), 1.0e-12)

    def test_paired_dispatch_routes_upwind_operators(self):
        npts = 17
        nf = 2
        dx = 0.1
        dy = 0.2
        order = 6
        u = _linear_field(npts, npts, nf, dx, dy)

        cases = [
            (sbp_upwind_drp.sbp_dx_plus_2d, kernels.derivative_x_plus_2d, dx),
            (sbp_upwind_drp.sbp_dx_minus_2d, kernels.derivative_x_minus_2d, dx),
            (sbp_upwind_drp.sbp_dy_plus_2d, kernels.derivative_y_plus_2d, dy),
            (sbp_upwind_drp.sbp_dy_minus_2d, kernels.derivative_y_minus_2d, dy),
        ]
        for direct_fn, dispatch_fn, spacing in cases:
            with self.subTest(dispatch=dispatch_fn.__name__):
                direct = np.empty_like(u)
                routed = np.empty_like(u)
                direct_fn(direct, u, npts, npts, nf, spacing, order)
                dispatch_fn(
                    routed, u, npts, npts, nf, spacing, order,
                    kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
                np.testing.assert_allclose(routed, direct, atol=0.0, rtol=0.0)

    def test_paired_dispatch_rejects_non_upwind_family(self):
        u = np.zeros((9, 9, 1), dtype=np.float64)
        out = np.zeros_like(u)
        with self.assertRaises(ValueError):
            kernels.derivative_x_plus_2d(
                out, u, 9, 9, 1, 0.1, 4,
                kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)

    def test_upwind_drp_rate_assembly_matches_central_for_linear_fields(self):
        nx = ny = 17
        nf = 5
        dx = 0.1
        dy = 0.2
        order = 6
        rho = 2.6702
        mu = rho * 3.464**2
        twomulam = rho * 6.0**2

        F_l = _linear_field(nx, ny, nf, dx, dy)
        F_r = 1.25 * F_l

        dxf_l = np.empty_like(F_l)
        dyf_l = np.empty_like(F_l)
        dxf_r = np.empty_like(F_r)
        dyf_r = np.empty_like(F_r)
        kernels.derivative_x_2d(
            dxf_l, F_l, nx, ny, nf, dx, order,
            kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_y_2d(
            dyf_l, F_l, nx, ny, nf, dy, order,
            kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_x_2d(
            dxf_r, F_r, nx, ny, nf, dx, order,
            kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_y_2d(
            dyf_r, F_r, nx, ny, nf, dy, order,
            kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)
        central_l = np.empty_like(F_l)
        central_r = np.empty_like(F_r)
        rates._assemble_rates_2d(
            central_l, central_r, dxf_l, dyf_l, dxf_r, dyf_r,
            rho, twomulam, mu, nx, ny, kernels.MODE_II)

        dpx_l = np.empty_like(F_l)
        dmx_l = np.empty_like(F_l)
        dpy_l = np.empty_like(F_l)
        dmy_l = np.empty_like(F_l)
        dpx_r = np.empty_like(F_r)
        dmx_r = np.empty_like(F_r)
        dpy_r = np.empty_like(F_r)
        dmy_r = np.empty_like(F_r)
        kernels.derivative_x_plus_2d(
            dpx_l, F_l, nx, ny, nf, dx, order,
            kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_x_minus_2d(
            dmx_l, F_l, nx, ny, nf, dx, order,
            kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_y_plus_2d(
            dpy_l, F_l, nx, ny, nf, dy, order,
            kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_y_minus_2d(
            dmy_l, F_l, nx, ny, nf, dy, order,
            kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_x_plus_2d(
            dpx_r, F_r, nx, ny, nf, dx, order,
            kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_x_minus_2d(
            dmx_r, F_r, nx, ny, nf, dx, order,
            kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_y_plus_2d(
            dpy_r, F_r, nx, ny, nf, dy, order,
            kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
        kernels.derivative_y_minus_2d(
            dmy_r, F_r, nx, ny, nf, dy, order,
            kernels.FD_UPWIND_DRP_CODE, kernels.SBP_DIAGONAL_CODE)
        upwind_l = np.empty_like(F_l)
        upwind_r = np.empty_like(F_r)
        rates._assemble_rates_upwind_2d(
            upwind_l, upwind_r,
            dpx_l, dmx_l, dpy_l, dmy_l,
            dpx_r, dmx_r, dpy_r, dmy_r,
            rho, twomulam, mu, nx, ny, kernels.MODE_II)

        np.testing.assert_allclose(upwind_l, central_l, atol=2.0e-10, rtol=0.0)
        np.testing.assert_allclose(upwind_r, central_r, atol=2.0e-10, rtol=0.0)


if __name__ == '__main__':
    unittest.main()
