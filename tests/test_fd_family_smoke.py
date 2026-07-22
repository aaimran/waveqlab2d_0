import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import fd_2d as FD
import kernels


class FdFamilySmokeTests(unittest.TestCase):
    def _state(self, nx, ny, nf):
        f_l = np.zeros((nx, ny, nf), dtype=np.float64)
        f_r = np.zeros_like(f_l)
        slip = np.zeros(ny, dtype=np.float64)
        psi = np.full(ny, 0.6, dtype=np.float64)
        dslip = np.empty(ny, dtype=np.float64)
        dpsi = np.empty(ny, dtype=np.float64)
        fault_output0 = np.zeros((ny, 6), dtype=np.float64)
        y_arr = np.linspace(0.0, 1.0, ny)

        friction_params = np.zeros((12, ny), dtype=np.float64)
        friction_params[2, :] = 0.0
        friction_params[3, :] = 1.0
        friction_params[4, :] = 0.6
        friction_params[5, :] = 0.01
        friction_params[6, :] = 0.015
        friction_params[7, :] = 1.0e-6
        friction_params[8, :] = -120.0
        friction_params[9, :] = 0.6
        friction_params[10, :] = 0.4
        friction_params[11, :] = 1.0

        return (
            f_l,
            f_r,
            slip,
            psi,
            dslip,
            dpsi,
            fault_output0,
            friction_params,
            y_arr,
        )

    def test_elastic_rate_smoke_for_enabled_fd_families(self):
        cases = [
            (FD.FD_CENTRAL, 6),
            (FD.FD_UPWIND, 6),
            (FD.FD_UPWIND_DRP, 6),
        ]
        nx = ny = 17
        nf = 5
        dx = dy = 0.1
        rho = 2.6702
        mu = rho * 3.464**2
        twomulam = rho * 6.0**2

        for fd_type, order in cases:
            with self.subTest(fd_type=fd_type, order=order):
                (
                    f_l,
                    f_r,
                    slip,
                    psi,
                    dslip,
                    dpsi,
                    fault_output0,
                    friction_params,
                    y_arr,
                ) = self._state(nx, ny, nf)
                d_l = np.empty_like(f_l)
                d_r = np.empty_like(f_r)

                rate_fn = (
                    kernels.elastic_rate_2d
                    if fd_type == FD.FD_CENTRAL
                    else kernels.elastic_rate_paired_2d
                )
                rate_fn(
                    d_l,
                    d_r,
                    f_l,
                    f_r,
                    slip,
                    psi,
                    dslip,
                    dpsi,
                    fault_output0,
                    friction_params,
                    y_arr,
                    0.5,
                    0.0,
                    nx,
                    ny,
                    nf,
                    dx,
                    dy,
                    order,
                    FD.fd_type_code(fd_type),
                    FD.SBP_DIAGONAL_CODE,
                    np.zeros(4, dtype=np.float64),
                    np.zeros(4, dtype=np.float64),
                    rho,
                    twomulam,
                    mu,
                    kernels.MODE_II,
                    kernels.FRIC_SW,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    np.zeros(3, dtype=np.float64),
                )

                self.assertTrue(np.isfinite(d_l).all())
                self.assertTrue(np.isfinite(d_r).all())
                self.assertTrue(np.isfinite(dslip).all())
                self.assertTrue(np.isfinite(dpsi).all())
                self.assertTrue(np.isfinite(fault_output0).all())

    def test_asymmetric_q_rates_match_symmetric_rates_on_equal_grids(self):
        nx = ny = 17
        nf = 5
        dx = dy = 0.1
        rho = 2.6702
        mu = rho * 3.464**2
        twomulam = rho * 6.0**2
        rng = np.random.default_rng(7)
        tau = np.array([0.2, 0.5, 1.0, 2.0], dtype=np.float64)
        weight_p = np.full(4, 0.002, dtype=np.float64)
        weight_s = np.full(4, 0.003, dtype=np.float64)
        r_l = np.zeros(4, dtype=np.float64)
        r_r = np.zeros(4, dtype=np.float64)
        source_moment = np.zeros(nf, dtype=np.float64)
        sigma_x = np.linspace(0.2, 0.0, nx)
        sigma_y = np.linspace(0.0, 0.1, ny)

        for fd_type, order in (
                (FD.FD_CENTRAL, 6),
                (FD.FD_UPWIND, 6),
                (FD.FD_UPWIND_DRP, 6)):
            for use_pml in (False, True):
                with self.subTest(fd_type=fd_type, use_pml=use_pml):
                    state = self._state(nx, ny, nf)
                    f_l = rng.normal(scale=1.0e-4, size=(nx, ny, nf))
                    f_r = rng.normal(scale=1.0e-4, size=(nx, ny, nf))
                    slip, psi = state[2], state[3]
                    friction_params, y_arr = state[7], state[8]
                    q_l = rng.normal(scale=1.0e-6, size=(nx, ny, 4, 3))
                    q_r = rng.normal(scale=1.0e-6, size=(nx, ny, 4, 3))
                    q_ids = np.zeros((nx, ny), dtype=np.int64)

                    symmetric = (
                        kernels.elastic_rate_q_2d
                        if fd_type == FD.FD_CENTRAL
                        else kernels.elastic_rate_paired_q_2d
                    )
                    asymmetric = (
                        kernels.elastic_rate_q_asym_2d
                        if fd_type == FD.FD_CENTRAL
                        else kernels.elastic_rate_paired_q_asym_2d
                    )
                    if use_pml:
                        symmetric = (
                            kernels.elastic_rate_pml_q_2d
                            if fd_type == FD.FD_CENTRAL
                            else kernels.elastic_rate_paired_pml_q_2d
                        )
                        asymmetric = (
                            kernels.elastic_rate_pml_q_asym_2d
                            if fd_type == FD.FD_CENTRAL
                            else kernels.elastic_rate_paired_pml_q_asym_2d
                        )

                    def outputs(field_l, field_r, memory_l, memory_r):
                        return (
                            np.empty_like(field_l),
                            np.empty_like(field_r),
                            np.empty_like(memory_l),
                            np.empty_like(memory_r),
                            np.empty(ny),
                            np.empty(ny),
                            np.empty((ny, 6)),
                        )

                    s = outputs(f_l, f_r, q_l, q_r)
                    a = outputs(f_l, f_r, q_l, q_r)
                    common_tail = (
                        friction_params, y_arr, 0.5, 0.0,
                        FD.fd_type_code(fd_type), FD.SBP_DIAGONAL_CODE,
                        r_l, r_r, rho, twomulam, mu,
                        kernels.MODE_II, kernels.FRIC_NONE, 0.0,
                        1.0, 0.0, 1.0,
                        0, 0.0, 0.0, 0.0, 1.0, 0.0, source_moment,
                    )
                    q_tail = (tau, weight_p, tau, weight_s, 4, 0)

                    if use_pml:
                        aux_l = rng.normal(scale=1.0e-6, size=(nx, ny, 2 * nf))
                        aux_r = rng.normal(scale=1.0e-6, size=(nx, ny, 2 * nf))
                        s_aux_l = np.empty_like(aux_l)
                        s_aux_r = np.empty_like(aux_r)
                        a_aux_l = np.empty_like(aux_l)
                        a_aux_r = np.empty_like(aux_r)
                        symmetric(
                            s[0], s[1], s_aux_l, s_aux_r, s[2], s[3],
                            f_l, f_r, aux_l, aux_r, q_l, q_r, q_ids, q_ids,
                            slip, psi, s[4], s[5], s[6],
                            *common_tail[:4],
                            nx, ny, nf, dx, dy, order,
                            *common_tail[4:],
                            sigma_x, sigma_x, sigma_y, *q_tail)
                        asymmetric(
                            a[0], a[1], a_aux_l, a_aux_r, a[2], a[3],
                            f_l, f_r, aux_l, aux_r, q_l, q_r, q_ids, q_ids,
                            slip, psi, a[4], a[5], a[6],
                            *common_tail[:4],
                            nx, nx, ny, nf, dx, dx, dy, order,
                            *common_tail[4:],
                            sigma_x, sigma_x, sigma_y, *q_tail)
                        np.testing.assert_allclose(a_aux_l, s_aux_l, rtol=0.0, atol=1e-13)
                        np.testing.assert_allclose(a_aux_r, s_aux_r, rtol=0.0, atol=1e-13)
                    else:
                        symmetric(
                            s[0], s[1], s[2], s[3],
                            f_l, f_r, q_l, q_r, q_ids, q_ids,
                            slip, psi, s[4], s[5], s[6],
                            *common_tail[:4],
                            nx, ny, nf, dx, dy, order,
                            *common_tail[4:], *q_tail)
                        asymmetric(
                            a[0], a[1], a[2], a[3],
                            f_l, f_r, q_l, q_r, q_ids, q_ids,
                            slip, psi, a[4], a[5], a[6],
                            *common_tail[:4],
                            nx, nx, ny, nf, dx, dx, dy, order,
                            *common_tail[4:], *q_tail)

                    for actual, expected in zip(a, s, strict=True):
                        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-13)


if __name__ == '__main__':
    unittest.main()
