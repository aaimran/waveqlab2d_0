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
import kernels_2d
from kernels import sbp as sbp_compat
from kernels import sbp_central, sbp_upwind, sbp_upwind_drp


class KernelPackageTests(unittest.TestCase):
    def test_package_exports_expected_constants_and_entrypoints(self):
        self.assertEqual(kernels.FRIC_SW, kernels_2d.FRIC_SW)
        self.assertEqual(kernels.FRIC_RS, kernels_2d.FRIC_RS)
        self.assertEqual(kernels.MODE_II, kernels_2d.MODE_II)
        self.assertEqual(kernels.MODE_III, kernels_2d.MODE_III)

        names = [
            'sbp_dx_2d',
            'sbp_dy_2d',
            'sbp_dx_plus_2d',
            'sbp_dx_minus_2d',
            'sbp_dy_plus_2d',
            'sbp_dy_minus_2d',
            'sbp_drp_dx_plus_2d',
            'sbp_drp_dx_minus_2d',
            'sbp_drp_dy_plus_2d',
            'sbp_drp_dy_minus_2d',
            'upwind_h11',
            'upwind_norm_weights',
            'upwind_drp_h11',
            'upwind_drp_norm_weights',
            'derivative_x_2d',
            'derivative_y_2d',
            'derivative_x_plus_2d',
            'derivative_x_minus_2d',
            'derivative_y_plus_2d',
            'derivative_y_minus_2d',
            'boundary_weight_2d',
            '_h11',
            '_bc_x_left',
            '_bc_x_right',
            '_bc_y_bottom',
            '_bc_y_top',
            '_tau_strength_sw',
            '_regula_falsi',
            '_interface_kernel_2d',
            '_assemble_rates_2d',
            '_inject_source_2d',
            '_inject_source_interface_2d',
            'elastic_rate_2d',
            'elastic_rate_paired_2d',
            'elastic_rate_pml_2d',
            'elastic_rate_paired_pml_2d',
            'rk4_step_2d',
            'rk4_step_paired_2d',
            'rk4_step_pml_2d',
            'rk4_step_paired_pml_2d',
        ]
        for name in names:
            self.assertTrue(callable(getattr(kernels, name)))
            self.assertTrue(callable(getattr(kernels_2d, name)))

    def test_kernel_fd_codes_match_python_registry(self):
        self.assertEqual(kernels.FD_CENTRAL_CODE, FD.FD_CENTRAL_CODE)
        self.assertEqual(kernels.FD_UPWIND_CODE, FD.FD_UPWIND_CODE)
        self.assertEqual(kernels.FD_UPWIND_DRP_CODE, FD.FD_UPWIND_DRP_CODE)
        self.assertEqual(kernels.SBP_DIAGONAL_CODE, FD.SBP_DIAGONAL_CODE)

    def test_central_sbp_split_preserves_compatibility_aliases(self):
        self.assertIs(kernels.sbp_dx_2d, sbp_central.sbp_dx_2d)
        self.assertIs(kernels.sbp_dy_2d, sbp_central.sbp_dy_2d)
        self.assertIs(kernels._h11, sbp_central._h11)
        self.assertIs(sbp_compat.sbp_dx_2d, sbp_central.sbp_dx_2d)
        self.assertIs(sbp_compat.sbp_dy_2d, sbp_central.sbp_dy_2d)
        self.assertIs(sbp_compat._h11, sbp_central._h11)

    def test_fd_dispatch_routes_central_sbp(self):
        u = np.arange(7 * 5 * 1, dtype=np.float64).reshape(7, 5, 1)
        direct = np.zeros_like(u)
        routed = np.zeros_like(u)
        kernels.sbp_dx_2d(direct, u, 7, 5, 1, 0.25, 2)
        kernels.derivative_x_2d(
            routed, u, 7, 5, 1, 0.25, 2,
            kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)
        np.testing.assert_allclose(routed, direct)
        self.assertAlmostEqual(
            kernels.boundary_weight_2d(
                4, 0.25, kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE),
            kernels._h11(4, 0.25),
        )

    def test_fd_dispatch_rejects_unimplemented_family(self):
        u = np.zeros((7, 5, 1), dtype=np.float64)
        out = np.zeros_like(u)
        with self.assertRaises(ValueError):
            kernels.derivative_x_2d(
                out, u, 7, 5, 1, 0.25, 4,
                kernels.FD_UPWIND_CODE, kernels.SBP_DIAGONAL_CODE)

    def test_upwind_modules_are_available(self):
        self.assertEqual(sbp_upwind.SUPPORTED_ORDERS, (4, 5, 6, 7))
        self.assertEqual(sbp_upwind_drp.SUPPORTED_ORDERS, (4, 5, 6, 7))
        self.assertGreater(sbp_upwind.h11(4, 1.0), 0.0)
        self.assertGreater(sbp_upwind_drp.h11(6, 1.0), 0.0)

    def test_extracted_friction_helpers_remain_available(self):
        self.assertAlmostEqual(
            kernels._tau_strength_sw(0.2, 0.6, 0.4, 100.0, 1.0),
            kernels_2d._tau_strength_sw(0.2, 0.6, 0.4, 100.0, 1.0),
        )
        self.assertAlmostEqual(
            kernels._regula_falsi(1.0e-12, 50.0, 4.0, 120.0, 0.4, 1.0e-6, 0.008),
            kernels_2d._regula_falsi(1.0e-12, 50.0, 4.0, 120.0, 0.4, 1.0e-6, 0.008),
        )

    def test_rate_state_solver_handles_large_state_variable(self):
        value = kernels._regula_falsi(
            1.0e-12, 164.0, 4.624, 120.0, 15.0, 1.0e-6, 0.008)
        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(value, 0.0)

    def test_extracted_source_injection_modifies_expected_arrays(self):
        D = np.zeros((5, 5, 3), dtype=np.float64)
        moment = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        kernels._inject_source_2d(
            D, 0.0, 5, 5,
            0.0, 0.2, 0.2, 0.0, 0.1, 1.0,
            moment, 0.1, 0.1, 0)
        self.assertGreater(np.abs(D[:, :, 0]).sum(), 0.0)
        self.assertEqual(np.abs(D[:, :, 1:]).sum(), 0.0)

        D_l = np.zeros((5, 5, 3), dtype=np.float64)
        D_r = np.zeros((5, 5, 3), dtype=np.float64)
        kernels._inject_source_interface_2d(
            D_l, D_r, 0.0, 5, 5,
            0.0, 0.2, 0.0, 0.1, 1.0,
            moment, 0.1, 0.1, 0)
        self.assertGreater(np.abs(D_l[:, :, 0]).sum(), 0.0)
        self.assertGreater(np.abs(D_r[:, :, 0]).sum(), 0.0)

    def test_extracted_boundary_kernels_modify_expected_edges(self):
        rho = 2.6702
        mu = rho * 3.464**2
        twomulam = rho * 6.0**2
        hx = 0.5
        hy = 0.5
        F = np.ones((5, 5, 5), dtype=np.float64)

        D = np.zeros_like(F)
        kernels._bc_x_left(D, F, rho, twomulam, mu, hx, 0.0)
        self.assertGreater(np.abs(D[0, :, :]).sum(), 0.0)
        self.assertEqual(np.abs(D[1:, :, :]).sum(), 0.0)

        D = np.zeros_like(F)
        kernels._bc_x_right(D, F, rho, twomulam, mu, hx, 0.0, 5)
        self.assertGreater(np.abs(D[-1, :, :]).sum(), 0.0)
        self.assertEqual(np.abs(D[:-1, :, :]).sum(), 0.0)

        D = np.zeros_like(F)
        kernels._bc_y_bottom(D, F, rho, twomulam, mu, hy, 0.0)
        self.assertGreater(np.abs(D[:, 0, :]).sum(), 0.0)
        self.assertEqual(np.abs(D[:, 1:, :]).sum(), 0.0)

        D = np.zeros_like(F)
        kernels._bc_y_top(D, F, rho, twomulam, mu, hy, 0.0, 5)
        self.assertGreater(np.abs(D[:, -1, :]).sum(), 0.0)
        self.assertEqual(np.abs(D[:, :-1, :]).sum(), 0.0)

    def test_mode_iii_boundary_kernels_modify_expected_edges(self):
        rho = 2.6702
        mu = rho * 3.464**2
        twomulam = rho * 6.0**2
        hx = 0.5
        hy = 0.5
        F = np.ones((5, 5, 3), dtype=np.float64)

        D = np.zeros_like(F)
        kernels._bc_x_left(D, F, rho, twomulam, mu, hx, 0.0, kernels.MODE_III)
        self.assertGreater(np.abs(D[0, :, :]).sum(), 0.0)
        self.assertEqual(np.abs(D[1:, :, :]).sum(), 0.0)

        D = np.zeros_like(F)
        kernels._bc_x_right(D, F, rho, twomulam, mu, hx, 0.0, 5, kernels.MODE_III)
        self.assertGreater(np.abs(D[-1, :, :]).sum(), 0.0)
        self.assertEqual(np.abs(D[:-1, :, :]).sum(), 0.0)

        D = np.zeros_like(F)
        kernels._bc_y_bottom(D, F, rho, twomulam, mu, hy, 0.0, kernels.MODE_III)
        self.assertGreater(np.abs(D[:, 0, :]).sum(), 0.0)
        self.assertEqual(np.abs(D[:, 1:, :]).sum(), 0.0)

        D = np.zeros_like(F)
        kernels._bc_y_top(D, F, rho, twomulam, mu, hy, 0.0, 5, kernels.MODE_III)
        self.assertGreater(np.abs(D[:, -1, :]).sum(), 0.0)
        self.assertEqual(np.abs(D[:, :-1, :]).sum(), 0.0)

    def test_extracted_interface_kernel_updates_fault_state(self):
        nx = 5
        ny = 5
        nf = 5
        rho = 2.6702
        mu = rho * 3.464**2
        twomulam = rho * 6.0**2

        D_l = np.zeros((nx, ny, nf), dtype=np.float64)
        D_r = np.zeros((nx, ny, nf), dtype=np.float64)
        F_l = np.zeros_like(D_l)
        F_r = np.zeros_like(D_r)
        slip = np.zeros(ny, dtype=np.float64)
        psi = np.zeros(ny, dtype=np.float64)
        dslip = np.zeros(ny, dtype=np.float64)
        dpsi = np.zeros(ny, dtype=np.float64)
        fault_output0 = np.zeros((ny, 6), dtype=np.float64)
        y_arr = np.linspace(0.0, 1.0, ny)

        fp = np.ones((12, ny), dtype=np.float64)
        fp[2, :] = 100.0
        fp[3, :] = 1.0
        fp[4, :] = 1.0
        fp[6, :] = 1.0
        fp[7, :] = 1.0
        fp[8, :] = -120.0
        fp[9, :] = 0.6
        fp[10, :] = 0.4
        fp[11, :] = 1.0

        kernels._interface_kernel_2d(
            D_l, D_r, F_l, F_r,
            slip, psi, dslip, dpsi,
            fp, fault_output0,
            nx, ny, nf, 0.5,
            rho, twomulam, mu,
            kernels.MODE_II, 0.0, y_arr, 0.5,
            kernels.FRIC_SW, 1.0,
            3.0, 25.0, 1.0)

        self.assertTrue(np.isfinite(D_l).all())
        self.assertTrue(np.isfinite(D_r).all())
        self.assertTrue(np.isfinite(dslip).all())
        self.assertGreater(dslip.sum(), 0.0)
        self.assertGreater(np.abs(D_l[-1, :, :]).sum(), 0.0)
        self.assertGreater(np.abs(D_r[0, :, :]).sum(), 0.0)
        self.assertAlmostEqual(fault_output0[0, 3], 72.0)

    def test_extracted_assemble_rates_mode_ii_and_iii(self):
        rho = 2.6702
        mu = rho * 3.464**2
        twomulam = rho * 6.0**2

        D_l = np.zeros((3, 4, 5), dtype=np.float64)
        D_r = np.zeros_like(D_l)
        Dx_l = np.ones_like(D_l)
        Dy_l = np.ones_like(D_l) * 2.0
        Dx_r = np.ones_like(D_l) * 3.0
        Dy_r = np.ones_like(D_l) * 4.0
        kernels._assemble_rates_2d(D_l, D_r, Dx_l, Dy_l, Dx_r, Dy_r,
                                   rho, twomulam, mu, 3, 4, kernels.MODE_II)
        self.assertGreater(np.abs(D_l).sum(), 0.0)
        self.assertGreater(np.abs(D_r).sum(), 0.0)

        D_l3 = np.zeros((3, 4, 3), dtype=np.float64)
        D_r3 = np.zeros_like(D_l3)
        Dx_l3 = np.ones_like(D_l3)
        Dy_l3 = np.ones_like(D_l3) * 2.0
        Dx_r3 = np.ones_like(D_l3) * 3.0
        Dy_r3 = np.ones_like(D_l3) * 4.0
        kernels._assemble_rates_2d(D_l3, D_r3, Dx_l3, Dy_l3, Dx_r3, Dy_r3,
                                   rho, twomulam, mu, 3, 4, kernels.MODE_III)
        self.assertGreater(np.abs(D_l3).sum(), 0.0)
        self.assertGreater(np.abs(D_r3).sum(), 0.0)


if __name__ == '__main__':
    unittest.main()
