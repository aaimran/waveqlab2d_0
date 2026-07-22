import contextlib
import io
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import fd_2d as FD
import simulation_2d as Sim


class PmlSimulationSmokeTests(unittest.TestCase):
    def _write_input(self, directory, fd_type):
        order = 2 if fd_type == FD.FD_CENTRAL else 4
        min_grid = FD.minimum_grid_size(fd_type, order)
        pml_width = min_grid
        n = max(17, 3 * min_grid)
        path = os.path.join(directory, f'pml_{fd_type}.in')
        with open(path, 'w') as f:
            f.write(f'output_prefix = pml_{fd_type}\n')
            f.write('output_format = npz\n')
            f.write('output_compression = uncompressed\n')
            f.write('output_streaming = false\n')
            f.write('absorbing_method = pml\n')
            f.write(f'pml_width = {pml_width}\n')
            f.write('pml_profile_order = 3\n')
            f.write('pml_reflection_target = 1e-6\n')
            f.write('pml_max_damping = auto\n')
            f.write('pml_apply_x = true\n')
            f.write('pml_apply_y_bottom = false\n')
            f.write('pml_apply_y_top = true\n')
            f.write(f'fd_type = {fd_type}\n')
            f.write('sbp_family = diagonal\n')
            f.write(f'fd_order = {order}\n')
            f.write(f'order = {order}\n')
            f.write('Lx = 1.6\n')
            f.write('Ly = 1.6\n')
            f.write(f'nx = {n}\n')
            f.write(f'ny = {n}\n')
            f.write('dt = 0.001\n')
            f.write('tend = 0.001\n')
            f.write('iplot = 1\n')
            f.write('mode = II\n')
            f.write('fric_law = SW\n')
            f.write('Y0 = 0.8\n')
            f.write('M0 = 0.0\n')
        return path, n

    def test_pml_one_step_runs_for_enabled_fd_families(self):
        for fd_type in (FD.FD_CENTRAL, FD.FD_UPWIND, FD.FD_UPWIND_DRP):
            with self.subTest(fd_type=fd_type):
                with tempfile.TemporaryDirectory() as tmp:
                    os.makedirs(os.path.join(tmp, 'output'), exist_ok=True)
                    infile, n = self._write_input(tmp, fd_type)
                    with contextlib.redirect_stdout(io.StringIO()):
                        out_file = Sim.run_sim(infile, 1, tmp)

                    self.assertTrue(os.path.exists(out_file))
                    with np.load(out_file) as data:
                        self.assertEqual(data['DomainOutput_l'].shape, (n, n, 1, 5))
                        self.assertEqual(data['DomainOutput_r'].shape, (n, n, 1, 5))
                        self.assertEqual(data['FaultOutput'].shape, (n, 1, 6))
                        self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                        self.assertTrue(np.isfinite(data['DomainOutput_r']).all())
                        self.assertTrue(np.isfinite(data['FaultOutput']).all())


if __name__ == '__main__':
    unittest.main()
