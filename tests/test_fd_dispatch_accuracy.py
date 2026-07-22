import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import kernels


class FdDispatchAccuracyTests(unittest.TestCase):
    def _linear_field(self, nx, ny, nf, dx, dy):
        u = np.empty((nx, ny, nf), dtype=np.float64)
        for i in range(nx):
            for j in range(ny):
                for k in range(nf):
                    u[i, j, k] = 1.5 * i * dx - 2.0 * j * dy + 0.25 * k
        return u

    def test_central_dispatch_differentiates_linear_field_exactly(self):
        cases = [
            (2, 7),
            (4, 12),
            (6, 22),
        ]
        for order, npts in cases:
            with self.subTest(order=order):
                nx = ny = npts
                nf = 2
                dx = 0.1
                dy = 0.2
                u = self._linear_field(nx, ny, nf, dx, dy)
                dxu = np.empty_like(u)
                dyu = np.empty_like(u)

                kernels.derivative_x_2d(
                    dxu, u, nx, ny, nf, dx, order,
                    kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)
                kernels.derivative_y_2d(
                    dyu, u, nx, ny, nf, dy, order,
                    kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)

                np.testing.assert_allclose(dxu, 1.5, atol=1.0e-12, rtol=0.0)
                np.testing.assert_allclose(dyu, -2.0, atol=1.0e-12, rtol=0.0)

    def test_central_dispatch_preserves_constant_field(self):
        nx = ny = 19
        nf = 3
        u = np.full((nx, ny, nf), 7.25, dtype=np.float64)
        for order in (2, 4, 6):
            with self.subTest(order=order):
                dxu = np.empty_like(u)
                dyu = np.empty_like(u)
                kernels.derivative_x_2d(
                    dxu, u, nx, ny, nf, 0.1, order,
                    kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)
                kernels.derivative_y_2d(
                    dyu, u, nx, ny, nf, 0.1, order,
                    kernels.FD_CENTRAL_CODE, kernels.SBP_DIAGONAL_CODE)

                np.testing.assert_allclose(dxu, 0.0, atol=1.0e-12, rtol=0.0)
                np.testing.assert_allclose(dyu, 0.0, atol=1.0e-12, rtol=0.0)


if __name__ == '__main__':
    unittest.main()
