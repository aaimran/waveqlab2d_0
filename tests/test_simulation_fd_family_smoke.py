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


class SimulationFdFamilySmokeTests(unittest.TestCase):
    def _write_input(self, directory, fd_type):
        path = os.path.join(directory, f'{fd_type}.in')
        with open(path, 'w') as f:
            f.write(f'output_prefix = smoke_{fd_type}\n')
            f.write('output_format = npz\n')
            f.write('output_compression = uncompressed\n')
            f.write('output_streaming = false\n')
            f.write('absorbing_method = sat\n')
            f.write(f'fd_type = {fd_type}\n')
            f.write('sbp_family = diagonal\n')
            f.write('fd_order = 6\n')
            f.write('order = 6\n')
            f.write('Lx = 1.6\n')
            f.write('Ly = 1.6\n')
            f.write('nx = 17\n')
            f.write('ny = 17\n')
            f.write('dt = 0.001\n')
            f.write('tend = 0.001\n')
            f.write('iplot = 1\n')
            f.write('mode = II\n')
            f.write('fric_law = SW\n')
            f.write('Y0 = 0.8\n')
            f.write('M0 = 0.0\n')
        return path

    def test_run_sim_smoke_for_enabled_fd_families(self):
        for fd_type in (FD.FD_CENTRAL, FD.FD_UPWIND, FD.FD_UPWIND_DRP):
            with self.subTest(fd_type=fd_type):
                with tempfile.TemporaryDirectory() as tmp:
                    os.makedirs(os.path.join(tmp, 'output'), exist_ok=True)
                    infile = self._write_input(tmp, fd_type)
                    with contextlib.redirect_stdout(io.StringIO()):
                        out_file = Sim.run_sim(infile, 1, tmp)

                    self.assertTrue(os.path.exists(out_file))
                    with np.load(out_file) as data:
                        self.assertEqual(data['DomainOutput_l'].shape, (17, 17, 1, 5))
                        self.assertEqual(data['DomainOutput_r'].shape, (17, 17, 1, 5))
                        self.assertEqual(data['FaultOutput'].shape, (17, 1, 6))
                        self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                        self.assertTrue(np.isfinite(data['DomainOutput_r']).all())
                        self.assertTrue(np.isfinite(data['FaultOutput']).all())


if __name__ == '__main__':
    unittest.main()
