import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

try:
    import h5py
except ImportError:
    h5py = None

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import simulation_2d as Sim


class SimulationSmokeTests(unittest.TestCase):
    def test_output_timing_flag_controls_timing_archive(self):
        base_lines = [
            'output_prefix = timing_flag_smoke',
            'output_format = npz',
            'output_compression = uncompressed',
            'output_streaming = false',
            'iplot = 1',
            'Lx = 1.0',
            'Ly = 1.0',
            'nx = 17',
            'ny = 17',
            'cp = 6.0',
            'cs = 3.464',
            'rho = 2.6702',
            'cfl = 0.5',
            'tend = 0.004',
            'order = 2',
            'mode = II',
            'interface = none',
            'simulation_type = PointSource',
            'M0 = 0.01',
            'x0 = 0.25',
            'y0 = 0.5',
            't0 = 0.0',
            'T = 0.1',
        ]
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                with tempfile.TemporaryDirectory() as tmpdir:
                    infile = os.path.join(tmpdir, 'timing_flag.in')
                    with open(infile, 'w') as f:
                        f.write('\n'.join([
                            *base_lines,
                            f'output_timing = {str(enabled).lower()}',
                        ]))

                    with contextlib.redirect_stdout(io.StringIO()):
                        out_file = Sim.run_sim(infile, 1, tmpdir)

                    timing_dir = os.path.join(os.path.dirname(out_file), 'timing')
                    timing_files = (
                        [name for name in os.listdir(timing_dir) if name.endswith('_timing.npz')]
                        if os.path.isdir(timing_dir) else []
                    )
                    self.assertEqual(len(timing_files), int(enabled))

    def test_one_step_simulation_writes_expected_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            infile = os.path.join(tmpdir, 'smoke.in')
            with open(infile, 'w') as f:
                f.write('\n'.join([
                    'output_prefix = smoke_test',
                    'iplot = 1',
                    'Lx = 1.0',
                    'Ly = 1.0',
                    'nx = 17',
                    'ny = 17',
                    'cp = 6.0',
                    'cs = 3.464',
                    'rho = 2.6702',
                    'cfl = 0.5',
                    'tend = 0.004',
                    'order = 2',
                    'mode = II',
                    'fric_law = SW',
                    'Y0 = 0.5',
                    'Tau_0_SW = 70.0',
                    'alp_s = 0.677',
                    'alp_d = 0.525',
                    'D_c = 0.4',
                    'sigma_n = 120.0',
                ]))

            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(infile, 1, tmpdir)
            self.assertTrue(os.path.isfile(out_file))

            with np.load(out_file) as data:
                self.assertEqual(data['DomainOutput_l'].shape, (17, 17, 1, 5))
                self.assertEqual(data['DomainOutput_r'].shape, (17, 17, 1, 5))
                self.assertEqual(data['FaultOutput'].shape, (17, 1, 6))
                self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                self.assertTrue(np.isfinite(data['FaultOutput']).all())
                metadata = json.loads(str(data['metadata']))
                self.assertEqual(metadata['output_prefix'], 'smoke_test')
                self.assertEqual(metadata['numba_threads'], 1)

    def test_one_step_subdomain_simulation_writes_cropped_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            infile = os.path.join(tmpdir, 'smoke_subdomain.in')
            with open(infile, 'w') as f:
                f.write('\n'.join([
                    'output_prefix = smoke_subdomain',
                    'output_mode = subdomain',
                    'output_xlim = -0.5,0.5',
                    'output_ylim = 0.25,0.75',
                    'output_compression = uncompressed',
                    'iplot = 1',
                    'Lx = 1.0',
                    'Ly = 1.0',
                    'nx = 17',
                    'ny = 17',
                    'cp = 6.0',
                    'cs = 3.464',
                    'rho = 2.6702',
                    'cfl = 0.5',
                    'tend = 0.004',
                    'order = 2',
                    'mode = II',
                    'fric_law = SW',
                    'Y0 = 0.5',
                    'Tau_0_SW = 70.0',
                    'alp_s = 0.677',
                    'alp_d = 0.525',
                    'D_c = 0.4',
                    'sigma_n = 120.0',
                ]))

            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(infile, 1, tmpdir)

            with np.load(out_file) as data:
                self.assertEqual(data['DomainOutput_l'].shape, (9, 9, 1, 5))
                self.assertEqual(data['DomainOutput_r'].shape, (9, 9, 1, 5))
                self.assertEqual(data['FaultOutput'].shape, (9, 1, 6))
                np.testing.assert_allclose(data['x_l'], np.linspace(-0.5, 0.0, 9))
                np.testing.assert_allclose(data['x_r'], np.linspace(0.0, 0.5, 9))
                np.testing.assert_allclose(data['y_fault'], np.linspace(0.25, 0.75, 9))
                metadata = json.loads(str(data['metadata']))
                self.assertEqual(metadata['output_mode'], 'subdomain')
                self.assertEqual(metadata['output_nx_l'], 9)
                self.assertEqual(metadata['output_nx_r'], 9)
                self.assertEqual(metadata['output_ny'], 9)

    def test_point_source_runs_without_explicit_rupture_controls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            infile = os.path.join(tmpdir, 'smoke_point_source_minimal.in')
            with open(infile, 'w') as f:
                f.write('\n'.join([
                    'output_prefix = smoke_point_source_minimal',
                    'output_compression = uncompressed',
                    'iplot = 1',
                    'x_left_length = 1.0',
                    'x_right_length = 1.0',
                    'y_length = 1.0',
                    'x_left_resolution = 0.0625',
                    'x_right_resolution = 0.0625',
                    'y_resolution = 0.0625',
                    'cp = 6.0',
                    'cs = 3.464',
                    'rho = 2.6702',
                    'cfl = 0.5',
                    'tend = 0.004',
                    'order = 2',
                    'mode = II',
                    'interface = none',
                    'simulation_type = PointSource',
                    'source_type = Gaussian',
                    'M0 = 0.01',
                    'x0 = 0.0',
                    'y0 = 0.5',
                    't0 = 0.0',
                    'T = 0.1',
                ]))

            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(infile, 1, tmpdir)

            with np.load(out_file) as data:
                self.assertEqual(data['DomainOutput_l'].shape, (17, 17, 1, 5))
                self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                metadata = json.loads(str(data['metadata']))
                self.assertEqual(metadata['simulation_type'], 'PointSource')
                self.assertEqual(metadata['interface'], 'none')
                self.assertEqual(metadata['nx'], 17)
                self.assertEqual(metadata['ny'], 17)

    def test_asymmetric_x_point_source_smoke_for_fd_families(self):
        cases = [
            ('central', 2),
            ('central', 4),
            ('central', 6),
            ('upwind', 4),
            ('upwind', 5),
            ('upwind', 6),
            ('upwind', 7),
            ('upwind_drp', 4),
            ('upwind_drp', 5),
            ('upwind_drp', 6),
            ('upwind_drp', 7),
        ]
        for fd_type, order in cases:
            with self.subTest(fd_type=fd_type):
                with tempfile.TemporaryDirectory() as tmpdir:
                    infile = os.path.join(tmpdir, f'smoke_asym_{fd_type}.in')
                    with open(infile, 'w') as f:
                        f.write('\n'.join([
                            f'output_prefix = smoke_asym_{fd_type}',
                            'output_compression = uncompressed',
                            'iplot = 1',
                            'x_left_length = 3.0',
                            'x_right_length = 2.5',
                            'y_length = 2.5',
                            'x_left_resolution = 0.0625',
                            'x_right_resolution = 0.0625',
                            'y_resolution = 0.0625',
                            'cp = 6.0',
                            'cs = 3.464',
                            'rho = 2.6702',
                            'cfl = 0.5',
                            'tend = 0.004',
                            f'fd_type = {fd_type}',
                            f'fd_order = {order}',
                            f'order = {order}',
                            'mode = II',
                            'interface = none',
                            'simulation_type = PointSource',
                            'source_type = Gaussian',
                            'M0 = 0.01',
                            'x0 = 0.25',
                            'y0 = 1.25',
                            't0 = 0.0',
                            'T = 0.1',
                        ]))

                    with contextlib.redirect_stdout(io.StringIO()):
                        out_file = Sim.run_sim(infile, 1, tmpdir)

                    with np.load(out_file) as data:
                        self.assertEqual(data['DomainOutput_l'].shape, (49, 41, 1, 5))
                        self.assertEqual(data['DomainOutput_r'].shape, (41, 41, 1, 5))
                        np.testing.assert_allclose(data['x_l'][[0, -1]], [-3.0, 0.0])
                        np.testing.assert_allclose(data['x_r'][[0, -1]], [0.0, 2.5])
                        metadata = json.loads(str(data['metadata']))
                        self.assertTrue(metadata['asymmetric_x'])
                        self.assertEqual(metadata['nx_left'], 49)
                        self.assertEqual(metadata['nx_right'], 41)

    def test_asymmetric_x_pml_point_source_smoke_for_fd_families(self):
        cases = [
            ('central', 2),
            ('central', 4),
            ('central', 6),
            ('upwind', 4),
            ('upwind', 5),
            ('upwind', 6),
            ('upwind', 7),
            ('upwind_drp', 4),
            ('upwind_drp', 5),
            ('upwind_drp', 6),
            ('upwind_drp', 7),
        ]
        for fd_type, order in cases:
            with self.subTest(fd_type=fd_type):
                with tempfile.TemporaryDirectory() as tmpdir:
                    infile = os.path.join(tmpdir, f'smoke_asym_pml_{fd_type}.in')
                    with open(infile, 'w') as f:
                        f.write('\n'.join([
                            f'output_prefix = smoke_asym_pml_{fd_type}',
                            'output_compression = uncompressed',
                            'absorbing_method = pml',
                            'pml_width = 17',
                            'pml_x_left = true',
                            'pml_x_right = true',
                            'pml_y_surface = false',
                            'pml_y_depth = true',
                            'iplot = 1',
                            'x_left_length = 3.0',
                            'x_right_length = 2.5',
                            'y_length = 2.5',
                            'x_left_resolution = 0.0625',
                            'x_right_resolution = 0.0625',
                            'y_resolution = 0.0625',
                            'cp = 6.0',
                            'cs = 3.464',
                            'rho = 2.6702',
                            'cfl = 0.5',
                            'tend = 0.004',
                            f'fd_type = {fd_type}',
                            f'fd_order = {order}',
                            f'order = {order}',
                            'mode = II',
                            'interface = none',
                            'simulation_type = PointSource',
                            'source_type = Gaussian',
                            'M0 = 0.01',
                            'x0 = 0.25',
                            'y0 = 1.25',
                            't0 = 0.0',
                            'T = 0.1',
                        ]))

                    with contextlib.redirect_stdout(io.StringIO()):
                        out_file = Sim.run_sim(infile, 1, tmpdir)

                    with np.load(out_file) as data:
                        self.assertEqual(data['DomainOutput_l'].shape, (49, 41, 1, 5))
                        self.assertEqual(data['DomainOutput_r'].shape, (41, 41, 1, 5))
                        self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                        self.assertTrue(np.isfinite(data['DomainOutput_r']).all())
                        metadata = json.loads(str(data['metadata']))
                        self.assertEqual(metadata['absorbing_method'], 'pml')
                        self.assertEqual(metadata['fd_type'], fd_type)
                        self.assertTrue(metadata['asymmetric_x'])
                        self.assertEqual(metadata['nx_left'], 49)
                        self.assertEqual(metadata['nx_right'], 41)

    def test_mode_iii_point_source_none_interface_sat_and_pml_are_finite(self):
        for absorbing_method in ('sat', 'pml'):
            with self.subTest(absorbing_method=absorbing_method):
                with tempfile.TemporaryDirectory() as tmpdir:
                    infile = os.path.join(tmpdir, f'mode_iii_{absorbing_method}.in')
                    with open(infile, 'w') as f:
                        f.write('\n'.join([
                            'output_prefix = mode_iii_none',
                            f'absorbing_method = {absorbing_method}',
                            'pml_width = 4',
                            'pml_x_left = true',
                            'pml_x_right = true',
                            'pml_y_surface = false',
                            'pml_y_depth = true',
                            'iplot = 1',
                            'x_left_length = 1.0',
                            'x_right_length = 0.75',
                            'y_length = 1.0',
                            'x_left_resolution = 0.0625',
                            'x_right_resolution = 0.0625',
                            'y_resolution = 0.0625',
                            'cp = 6.0',
                            'cs = 3.464',
                            'rho = 2.6702',
                            'cfl = 0.5',
                            'tend = 0.02',
                            'fd_type = central',
                            'fd_order = 2',
                            'order = 2',
                            'mode = III',
                            'interface = none',
                            'simulation_type = PointSource',
                            'source_type = Gaussian',
                            'M0 = 0.001',
                            'x0 = 0.25',
                            'y0 = 0.5',
                            't0 = 0.0',
                            'T = 0.1',
                        ]))

                    with contextlib.redirect_stdout(io.StringIO()):
                        out_file = Sim.run_sim(infile, 1, tmpdir)

                    with np.load(out_file) as data:
                        self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                        self.assertTrue(np.isfinite(data['DomainOutput_r']).all())
                        self.assertTrue(np.isfinite(data['FaultOutput']).all())
                        state = data['FaultOutput'][:, :, 4:6]
                        np.testing.assert_allclose(
                            state, np.repeat(state[:, :1, :], state.shape[1], axis=1))

    @unittest.skipIf(h5py is None, "h5py is not installed")
    def test_one_step_streaming_hdf5_simulation_writes_expected_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            infile = os.path.join(tmpdir, 'smoke_hdf5.in')
            with open(infile, 'w') as f:
                f.write('\n'.join([
                    'output_prefix = smoke_hdf5',
                    'output_format = hdf5',
                    'output_compression = uncompressed',
                    'output_streaming = true',
                    'iplot = 1',
                    'Lx = 1.0',
                    'Ly = 1.0',
                    'nx = 17',
                    'ny = 17',
                    'cp = 6.0',
                    'cs = 3.464',
                    'rho = 2.6702',
                    'cfl = 0.5',
                    'tend = 0.004',
                    'order = 2',
                    'mode = II',
                    'fric_law = SW',
                    'Y0 = 0.5',
                    'Tau_0_SW = 70.0',
                    'alp_s = 0.677',
                    'alp_d = 0.525',
                    'D_c = 0.4',
                    'sigma_n = 120.0',
                ]))

            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(infile, 1, tmpdir)
            self.assertTrue(out_file.endswith('.h5'))
            self.assertTrue(os.path.isfile(out_file))

            with h5py.File(out_file, 'r') as data:
                self.assertEqual(data['DomainOutput_l'].shape, (17, 17, 1, 5))
                self.assertEqual(data['DomainOutput_r'].shape, (17, 17, 1, 5))
                self.assertEqual(data['FaultOutput'].shape, (17, 1, 6))
                self.assertTrue(np.isfinite(data['DomainOutput_l'][...]).all())
                self.assertTrue(np.isfinite(data['FaultOutput'][...]).all())
                metadata = json.loads(data.attrs['metadata'])
                self.assertEqual(metadata['output_prefix'], 'smoke_hdf5')
                self.assertEqual(metadata['output_format'], 'hdf5')

    def test_one_step_station_only_simulation_writes_station_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            stations = os.path.join(tmpdir, 'stations.csv')
            with open(stations, 'w') as f:
                f.write('name,side,x,y,component\n')
                f.write('STA,left,-0.5,0.5,all\n')

            infile = os.path.join(tmpdir, 'smoke_stations.in')
            with open(infile, 'w') as f:
                f.write('\n'.join([
                    'output_prefix = smoke_stations',
                    'output_mode = stations',
                    f'station_file = {stations}',
                    'station_stride = 1',
                    'output_compression = uncompressed',
                    'iplot = 1',
                    'Lx = 1.0',
                    'Ly = 1.0',
                    'nx = 17',
                    'ny = 17',
                    'cp = 6.0',
                    'cs = 3.464',
                    'rho = 2.6702',
                    'cfl = 0.5',
                    'tend = 0.004',
                    'order = 2',
                    'mode = II',
                    'fric_law = SW',
                    'Y0 = 0.5',
                    'Tau_0_SW = 70.0',
                    'alp_s = 0.677',
                    'alp_d = 0.525',
                    'D_c = 0.4',
                    'sigma_n = 120.0',
                ]))

            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(infile, 1, tmpdir)

            with np.load(out_file) as data:
                self.assertNotIn('DomainOutput_l', data.files)
                self.assertNotIn('DomainOutput_r', data.files)
                self.assertIn('StationOutput', data.files)
                self.assertEqual(data['StationOutput'].shape, (1, 1, 5))
                self.assertTrue(np.isfinite(data['StationOutput']).all())
                self.assertIn('FaultOutput', data.files)
                metadata = json.loads(str(data['metadata']))
                self.assertEqual(metadata['output_mode'], 'stations')
                self.assertEqual(metadata['n_stations'], 1)

    def test_one_step_domain_and_station_regression(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            stations = os.path.join(tmpdir, 'stations.csv')
            with open(stations, 'w') as f:
                f.write('name,side,x,y,component\n')
                f.write('STA,left,-0.5,0.5,all\n')

            infile = os.path.join(tmpdir, 'smoke_both.in')
            with open(infile, 'w') as f:
                f.write('\n'.join([
                    'output_prefix = smoke_both',
                    'output_mode = domain_and_stations',
                    f'station_file = {stations}',
                    'station_stride = 1',
                    'output_compression = uncompressed',
                    'iplot = 1',
                    'Lx = 1.0',
                    'Ly = 1.0',
                    'nx = 17',
                    'ny = 17',
                    'cp = 6.0',
                    'cs = 3.464',
                    'rho = 2.6702',
                    'cfl = 0.5',
                    'tend = 0.004',
                    'order = 2',
                    'mode = II',
                    'fric_law = SW',
                    'Y0 = 0.5',
                    'Tau_0_SW = 70.0',
                    'alp_s = 0.677',
                    'alp_d = 0.525',
                    'D_c = 0.4',
                    'sigma_n = 120.0',
                ]))

            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(infile, 1, tmpdir)

            with np.load(out_file) as data:
                self.assertIn('DomainOutput_l', data.files)
                self.assertIn('StationOutput', data.files)
                i = int(data['station_i'][0])
                j = int(data['station_j'][0])
                np.testing.assert_allclose(
                    data['StationOutput'][0, 0, :],
                    data['DomainOutput_l'][i, j, 0, :],
                    rtol=0.0,
                    atol=0.0)

    def test_one_step_constant_q_simulation_writes_finite_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            infile = os.path.join(tmpdir, 'smoke_constant_q.in')
            with open(infile, 'w') as f:
                f.write('\n'.join([
                    'output_prefix = smoke_constant_q',
                    'response = constant-Q',
                    'Qp = 120.0',
                    'Qs = 80.0',
                    'q_mechanisms = 4',
                    'q_fit_fmin = 0.1',
                    'q_fit_fmax = 5.0',
                    'iplot = 1',
                    'Lx = 1.0',
                    'Ly = 1.0',
                    'nx = 17',
                    'ny = 17',
                    'cp = 6.0',
                    'cs = 3.464',
                    'rho = 2.6702',
                    'cfl = 0.5',
                    'tend = 0.004',
                    'order = 2',
                    'mode = II',
                    'fric_law = SW',
                    'Y0 = 0.5',
                    'Tau_0_SW = 70.0',
                    'alp_s = 0.677',
                    'alp_d = 0.525',
                    'D_c = 0.4',
                    'sigma_n = 120.0',
                ]))

            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(infile, 1, tmpdir)

            with np.load(out_file) as data:
                self.assertEqual(data['DomainOutput_l'].shape, (17, 17, 1, 5))
                self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                metadata = json.loads(str(data['metadata']))
                self.assertEqual(metadata['response'], 'constant-Q')
                self.assertEqual(metadata['q_mechanisms'], 4)
                self.assertGreater(metadata['q_memory_mib'], 0.0)

    def test_one_step_frequency_q_pml_coarse_simulation_writes_finite_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            infile = os.path.join(tmpdir, 'smoke_frequency_q_pml.in')
            with open(infile, 'w') as f:
                f.write('\n'.join([
                    'output_prefix = smoke_frequency_q_pml',
                    'response = frequency-Q',
                    'q_storage = coarse_grained',
                    'coarse_grain = true',
                    'coarse_grain_tile_x = 2',
                    'coarse_grain_tile_y = 2',
                    'q_mechanisms = 8',
                    'Qp0 = 140.0',
                    'Qs0 = 90.0',
                    'q_gamma_p = 0.2',
                    'q_gamma_s = 0.3',
                    'q_fit_fmin = 0.1',
                    'q_fit_fmax = 5.0',
                    'absorbing_method = pml',
                    'pml_width = 4',
                    'iplot = 1',
                    'Lx = 1.0',
                    'Ly = 1.0',
                    'nx = 17',
                    'ny = 17',
                    'cp = 6.0',
                    'cs = 3.464',
                    'rho = 2.6702',
                    'cfl = 0.5',
                    'tend = 0.004',
                    'order = 2',
                    'mode = II',
                    'fric_law = SW',
                    'Y0 = 0.5',
                    'Tau_0_SW = 70.0',
                    'alp_s = 0.677',
                    'alp_d = 0.525',
                    'D_c = 0.4',
                    'sigma_n = 120.0',
                ]))

            with contextlib.redirect_stdout(io.StringIO()):
                out_file = Sim.run_sim(infile, 1, tmpdir)

            with np.load(out_file) as data:
                self.assertEqual(data['DomainOutput_l'].shape, (17, 17, 1, 5))
                self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                metadata = json.loads(str(data['metadata']))
                self.assertEqual(metadata['response'], 'frequency-Q')
                self.assertEqual(metadata['q_storage'], 'coarse_grained')
                self.assertLess(metadata['coarse_grain_memory_ratio'], 1.0)

    def test_one_step_paired_fd_q_sat_and_pml_smokes(self):
        cases = [
            ('upwind_q_sat', 'upwind', 'sat', 'constant-Q'),
            ('upwind_q_pml', 'upwind', 'pml', 'constant-Q'),
            ('upwind_drp_q_sat', 'upwind_drp', 'sat', 'frequency-Q'),
            ('upwind_drp_q_pml', 'upwind_drp', 'pml', 'frequency-Q'),
        ]
        for prefix, fd_type, absorbing_method, response in cases:
            with self.subTest(fd_type=fd_type, absorbing_method=absorbing_method):
                with tempfile.TemporaryDirectory() as tmpdir:
                    infile = os.path.join(tmpdir, f'{prefix}.in')
                    with open(infile, 'w') as f:
                        lines = [
                            f'output_prefix = {prefix}',
                            f'fd_type = {fd_type}',
                            'fd_order = 4',
                            'order = 4',
                            f'absorbing_method = {absorbing_method}',
                            'pml_width = 13',
                            f'response = {response}',
                            'q_mechanisms = 4',
                            'Qp = 120.0',
                            'Qs = 80.0',
                            'Qp0 = 120.0',
                            'Qs0 = 80.0',
                            'q_gamma_p = 0.2',
                            'q_gamma_s = 0.3',
                            'q_fit_fmin = 0.1',
                            'q_fit_fmax = 5.0',
                            'iplot = 1',
                            'Lx = 1.0',
                            'Ly = 1.0',
                            'nx = 31',
                            'ny = 31',
                            'cp = 6.0',
                            'cs = 3.464',
                            'rho = 2.6702',
                            'cfl = 0.5',
                            'tend = 0.004',
                            'mode = II',
                            'fric_law = SW',
                            'Y0 = 0.5',
                            'Tau_0_SW = 70.0',
                            'alp_s = 0.677',
                            'alp_d = 0.525',
                            'D_c = 0.4',
                            'sigma_n = 120.0',
                        ]
                        f.write('\n'.join(lines))

                    with contextlib.redirect_stdout(io.StringIO()):
                        out_file = Sim.run_sim(infile, 1, tmpdir)

                    with np.load(out_file) as data:
                        self.assertEqual(data['DomainOutput_l'].shape[:2], (31, 31))
                        self.assertEqual(data['DomainOutput_l'].shape[3], 5)
                        self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                        self.assertTrue(np.isfinite(data['FaultOutput']).all())
                        metadata = json.loads(str(data['metadata']))
                        self.assertEqual(metadata['fd_type'], fd_type)
                        self.assertEqual(metadata['absorbing_method'], absorbing_method)
                        self.assertEqual(metadata['response'], response)
                        self.assertGreater(metadata['q_memory_mib'], 0.0)

    def test_asymmetric_x_q_sat_and_pml_smokes_for_fd_families(self):
        cases = [
            ('central', 2, 'sat', 'constant-Q', 'conventional'),
            ('central', 4, 'pml', 'frequency-Q', 'coarse_grained'),
            ('central', 6, 'sat', 'constant-Q', 'coarse_grained'),
            ('upwind', 4, 'sat', 'constant-Q', 'conventional'),
            ('upwind', 5, 'pml', 'frequency-Q', 'coarse_grained'),
            ('upwind', 6, 'sat', 'constant-Q', 'coarse_grained'),
            ('upwind', 7, 'pml', 'frequency-Q', 'conventional'),
            ('upwind_drp', 4, 'sat', 'constant-Q', 'conventional'),
            ('upwind_drp', 5, 'pml', 'frequency-Q', 'coarse_grained'),
            ('upwind_drp', 6, 'sat', 'constant-Q', 'coarse_grained'),
            ('upwind_drp', 7, 'pml', 'frequency-Q', 'conventional'),
        ]
        for fd_type, order, absorbing_method, response, storage in cases:
            with self.subTest(
                    fd_type=fd_type, absorbing_method=absorbing_method, response=response):
                with tempfile.TemporaryDirectory() as tmpdir:
                    infile = os.path.join(
                        tmpdir, f'asym_q_{fd_type}_{absorbing_method}_{response}.in')
                    lines = [
                        'output_prefix = asym_q',
                        f'fd_type = {fd_type}',
                        f'fd_order = {order}',
                        f'order = {order}',
                        f'absorbing_method = {absorbing_method}',
                        'pml_width = 17',
                        f'response = {response}',
                        f'q_storage = {storage}',
                        f'coarse_grain = {str(storage == "coarse_grained").lower()}',
                        'q_mechanisms = 4',
                        'Qp = 120.0',
                        'Qs = 80.0',
                        'Qp0 = 120.0',
                        'Qs0 = 80.0',
                        'q_gamma_p = 0.2',
                        'q_gamma_s = 0.3',
                        'q_fit_fmin = 0.1',
                        'q_fit_fmax = 5.0',
                        'iplot = 1',
                        'x_left_length = 3.0',
                        'x_right_length = 2.5',
                        'y_length = 2.5',
                        'x_left_resolution = 0.0625',
                        'x_right_resolution = 0.0625',
                        'y_resolution = 0.0625',
                        'cp = 6.0',
                        'cs = 3.464',
                        'rho = 2.6702',
                        'cfl = 0.5',
                        'tend = 0.004',
                        'mode = II',
                        'interface = none',
                        'simulation_type = PointSource',
                        'source_type = Gaussian',
                        'M0 = 0.01',
                        'x0 = 0.25',
                        'y0 = 1.25',
                        't0 = 0.0',
                        'T = 0.1',
                    ]
                    with open(infile, 'w') as f:
                        f.write('\n'.join(lines))

                    with contextlib.redirect_stdout(io.StringIO()):
                        out_file = Sim.run_sim(infile, 1, tmpdir)

                    with np.load(out_file) as data:
                        self.assertEqual(data['DomainOutput_l'].shape, (49, 41, 1, 5))
                        self.assertEqual(data['DomainOutput_r'].shape, (41, 41, 1, 5))
                        self.assertTrue(np.isfinite(data['DomainOutput_l']).all())
                        self.assertTrue(np.isfinite(data['DomainOutput_r']).all())
                        metadata = json.loads(str(data['metadata']))
                        self.assertTrue(metadata['asymmetric_x'])
                        self.assertEqual(metadata['fd_type'], fd_type)
                        self.assertEqual(metadata['absorbing_method'], absorbing_method)
                        self.assertEqual(metadata['response'], response)
                        self.assertGreater(metadata['q_memory_mib'], 0.0)


if __name__ == '__main__':
    unittest.main()
