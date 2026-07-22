import contextlib
import glob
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

import config_2d as C
import domain_2d as D
import fault_2d as Fault
import fd_2d as FD
import models_2d as M
import output_window_2d as OW
import output_writer_2d as O
import pml_2d as PML
import q_2d as Q
import source_2d as Src
import stations_2d as Stations


class ModularHelperTests(unittest.TestCase):
    def _base_params(self, overrides=None):
        user = {
            'output_prefix': 'test_modular',
            'Lx': 1.0,
            'Ly': 1.0,
            'nx': 17,
            'ny': 17,
            'tend': 0.004,
            'order': 2,
            'mode': 'II',
            'fric_law': 'SW',
            'Y0': 0.5,
        }
        if overrides:
            user.update(overrides)
        return C.build_params(user, 1)

    def test_parse_infile_and_build_params(self):
        with tempfile.NamedTemporaryFile('w', suffix='.in', delete=False) as f:
            f.write('output_prefix = parsed_case\n')
            f.write('nx = 17\n')
            f.write('ny = 19\n')
            f.write('order = 4\n')
            f.write('fd_order = 4\n')
            f.write('fd_type = central\n')
            f.write('sbp_family = diagonal\n')
            f.write('mode = iii\n')
            f.write('fric_law = rs\n')
            f.write('output_format = hdf5\n')
            f.write('output_compression = uncompressed\n')
            f.write('output_streaming = true\n')
            f.write('absorbing_method = pml\n')
            f.write('pml_width = 8\n')
            f.write('pml_profile_order = 4\n')
            f.write('pml_reflection_target = 1e-5\n')
            f.write('pml_max_damping = auto\n')
            f.write('pml_apply_x = true\n')
            f.write('pml_apply_y_bottom = false\n')
            f.write('pml_apply_y_top = true\n')
            path = f.name

        try:
            parsed = C.parse_infile(path)
        finally:
            os.remove(path)

        p = C.build_params(parsed, 2)
        self.assertEqual(p['output_prefix'], 'parsed_case')
        self.assertEqual(p['nx'], 17)
        self.assertEqual(p['ny'], 19)
        self.assertEqual(p['order'], 4)
        self.assertEqual(p['fd_order'], 4)
        self.assertEqual(p['fd_type'], 'central')
        self.assertEqual(p['sbp_family'], 'diagonal')
        self.assertEqual(p['fd_type_code'], FD.FD_CENTRAL_CODE)
        self.assertEqual(p['sbp_family_code'], FD.SBP_DIAGONAL_CODE)
        self.assertEqual(p['mode'], 'III')
        self.assertEqual(p['fric_law'], 'RS')
        self.assertEqual(p['output_format'], 'hdf5')
        self.assertEqual(p['output_compression'], 'uncompressed')
        self.assertTrue(p['output_streaming'])
        self.assertTrue(p['output_timing'])
        self.assertEqual(p['output_mode'], 'domain')
        self.assertEqual(p['station_file'], 'none')
        self.assertEqual(p['station_stride'], 1)
        self.assertEqual(p['station_interpolation'], 'nearest')
        self.assertTrue(p['station_include_fault'])
        self.assertEqual(p['response'], Q.RESPONSE_ELASTIC)
        self.assertEqual(p['q_storage'], 'conventional')
        self.assertFalse(p['coarse_grain'])
        self.assertEqual(p['q_mechanisms'], 8)
        self.assertEqual(p['q_coeff_source'], 'builtin')
        self.assertEqual(p['absorbing_method'], 'pml')
        self.assertEqual(p['pml_width'], 8)
        self.assertEqual(p['pml_profile_order'], 4)
        self.assertAlmostEqual(p['pml_reflection_target'], 1e-5)
        self.assertEqual(p['pml_max_damping'], 'auto')
        self.assertTrue(p['pml_apply_x'])
        self.assertFalse(p['pml_apply_y_bottom'])
        self.assertTrue(p['pml_apply_y_top'])
        self.assertEqual(p['nf'], 3)
        self.assertEqual(p['num_threads'], 2)
        self.assertGreater(p['dt'], 0.0)

    def test_order_dependent_grid_validation(self):
        p = self._base_params({'order': 6, 'nx': 16, 'ny': 17})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

    def test_fd_order_defaults_and_validation(self):
        p = self._base_params({'order': 4})
        C.validate(p)
        self.assertEqual(p['fd_type'], 'central')
        self.assertEqual(p['sbp_family'], 'diagonal')
        self.assertEqual(p['fd_order'], 4)
        self.assertEqual(p['order'], 4)

        p = self._base_params({'order': 4, 'fd_order': 5})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

        p = self._base_params({'fd_type': 'upwind'})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

        p = self._base_params({'fd_type': 'upwind_drp'})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

        p = self._base_params({'order': 8, 'fd_order': 8})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

        p = self._base_params({'sbp_family': 'restricted'})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

        p = self._base_params({'fd_order': 5, 'order': 5})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

    def test_upwind_fd_validation_accepts_implemented_orders(self):
        p = self._base_params({'fd_type': 'upwind', 'fd_order': 4, 'order': 4})
        C.validate(p)
        self.assertEqual(p['fd_type_code'], FD.FD_UPWIND_CODE)

        p = self._base_params({
            'fd_type': 'upwind_drp',
            'fd_order': 6,
            'order': 6,
            'nx': 17,
            'ny': 17,
        })
        C.validate(p)
        self.assertEqual(p['fd_type_code'], FD.FD_UPWIND_DRP_CODE)

    def test_fd_order_registry_matches_current_scope(self):
        self.assertEqual(FD.IMPLEMENTED_FD_ORDERS[FD.FD_CENTRAL], (2, 4, 6))
        self.assertEqual(FD.IMPLEMENTED_FD_ORDERS[FD.FD_UPWIND], (4, 5, 6, 7))
        self.assertEqual(FD.IMPLEMENTED_FD_ORDERS[FD.FD_UPWIND_DRP], (4, 5, 6, 7))
        self.assertEqual(FD.PRODUCTION_FD_ORDERS[FD.FD_CENTRAL], (2, 4, 6))
        self.assertEqual(FD.PRODUCTION_FD_ORDERS[FD.FD_UPWIND], (4, 5, 6, 7))
        self.assertEqual(FD.PRODUCTION_FD_ORDERS[FD.FD_UPWIND_DRP], (4, 5, 6, 7))
        self.assertEqual(FD.PLANNED_FD_ORDERS[FD.FD_CENTRAL], (2, 4, 6))
        self.assertEqual(FD.PLANNED_FD_ORDERS[FD.FD_UPWIND], (4, 5, 6, 7))
        self.assertEqual(FD.PLANNED_FD_ORDERS[FD.FD_UPWIND_DRP], (4, 5, 6, 7))
        self.assertEqual(FD.fd_type_code(FD.FD_CENTRAL), FD.FD_CENTRAL_CODE)
        self.assertEqual(FD.fd_type_code(FD.FD_UPWIND), FD.FD_UPWIND_CODE)
        self.assertEqual(FD.fd_type_code(FD.FD_UPWIND_DRP), FD.FD_UPWIND_DRP_CODE)
        self.assertEqual(FD.sbp_family_code(FD.SBP_DIAGONAL), FD.SBP_DIAGONAL_CODE)
        self.assertEqual(FD.minimum_grid_size(FD.FD_CENTRAL, 2), 4)
        self.assertEqual(FD.minimum_grid_size(FD.FD_CENTRAL, 4), 8)
        self.assertEqual(FD.minimum_grid_size(FD.FD_CENTRAL, 6), 17)
        self.assertEqual(FD.minimum_grid_size(FD.FD_UPWIND, 4), 9)
        self.assertEqual(FD.minimum_grid_size(FD.FD_UPWIND, 7), 13)
        self.assertEqual(FD.minimum_grid_size(FD.FD_UPWIND_DRP, 4), 13)
        self.assertEqual(FD.minimum_grid_size(FD.FD_UPWIND_DRP, 7), 17)
        self.assertTrue(FD.coefficient_status(FD.FD_CENTRAL, 6)['implemented'])
        self.assertEqual(
            FD.coefficient_status(FD.FD_CENTRAL, 6)['source'],
            'src/kernels/sbp_central.py',
        )
        self.assertTrue(FD.coefficient_status(FD.FD_UPWIND, 4)['implemented'])
        self.assertTrue(FD.coefficient_status(FD.FD_UPWIND_DRP, 7)['implemented'])

    def test_fd_settings_are_run_id_inputs_but_codes_are_derived(self):
        p_order2 = self._base_params({'order': 2})
        p_order4 = self._base_params({'order': 4, 'nx': 19, 'ny': 19})
        C.validate(p_order2)
        C.validate(p_order4)
        self.assertNotEqual(C.make_run_id(p_order2), C.make_run_id(p_order4))

        p_with_code_noise = dict(p_order2)
        p_with_code_noise['fd_type_code'] = 999
        p_with_code_noise['sbp_family_code'] = 999
        self.assertEqual(C.make_run_id(p_order2), C.make_run_id(p_with_code_noise))

    def test_q_response_validation_and_run_id(self):
        p = self._base_params({
            'response': 'constant-Q',
            'Qp': 120.0,
            'Qs': 80.0,
            'q_mechanisms': 4,
        })
        C.validate(p)
        model = Q.build_q_model(p)
        self.assertTrue(model.enabled)
        self.assertEqual(model.response, Q.RESPONSE_CONSTANT_Q)
        self.assertEqual(model.n_mech, 4)
        self.assertEqual(model.tau_p.shape, (4,))
        self.assertTrue(np.isfinite(model.weight_s).all())
        self.assertGreater(model.memory_mib, 0.0)

        p_elastic = self._base_params()
        C.validate(p_elastic)
        self.assertNotEqual(C.make_run_id(p_elastic), C.make_run_id(p))

        p_bad_mode = self._base_params({'response': 'constant-Q', 'mode': 'III'})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p_bad_mode)

        p_upwind = self._base_params({
            'response': 'constant-Q',
            'fd_type': 'upwind',
            'fd_order': 4,
            'order': 4,
        })
        C.validate(p_upwind)
        self.assertEqual(p_upwind['fd_type_code'], FD.FD_UPWIND_CODE)

        p_upwind_drp = self._base_params({
            'response': 'frequency-Q',
            'fd_type': 'upwind_drp',
            'fd_order': 6,
            'order': 6,
            'Qp0': 120.0,
            'Qs0': 80.0,
        })
        C.validate(p_upwind_drp)
        self.assertEqual(p_upwind_drp['fd_type_code'], FD.FD_UPWIND_DRP_CODE)

    def test_frequency_q_and_coarse_grain_model(self):
        p = self._base_params({
            'response': 'frequency-Q',
            'q_mechanisms': 8,
            'q_storage': 'coarse_grained',
            'coarse_grain': True,
            'coarse_grain_tile_x': 2,
            'coarse_grain_tile_y': 3,
            'Qp0': 150.0,
            'Qs0': 90.0,
            'q_gamma_p': 0.2,
            'q_gamma_s': 0.3,
        })
        C.validate(p)
        model = Q.build_q_model(p)
        ids_l, ids_r = Q.build_coarse_mechanism_ids(p)
        self.assertTrue(model.enabled)
        self.assertEqual(model.storage, 'coarse_grained')
        self.assertEqual(Q.q_memory_shape(p), (17, 17, 1, 3))
        self.assertLess(model.coarse_grain_memory_ratio, 1.0)
        self.assertEqual(ids_l.shape, (17, 17))
        self.assertEqual(ids_r.shape, (17, 17))
        self.assertGreaterEqual(ids_l.min(), 0)
        self.assertLess(ids_l.max(), 8)

    def test_repository_inputs_have_explicit_valid_fd_settings(self):
        input_paths = sorted(glob.glob(os.path.join(ROOT, 'input', '*.in')))
        self.assertGreater(input_paths, [])
        for path in input_paths:
            with self.subTest(input=os.path.basename(path)):
                parsed = C.parse_infile(path)
                p = C.build_params(parsed, 1)
                C.validate(p)
                self.assertIn('fd_type', parsed)
                self.assertIn('sbp_family', parsed)
                self.assertIn('fd_order', parsed)
                self.assertEqual(p['fd_type'], FD.FD_CENTRAL)
                self.assertEqual(p['sbp_family'], FD.SBP_DIAGONAL)
                self.assertIn(p['fd_order'], FD.implemented_orders(p['fd_type']))
                self.assertEqual(p['order'], p['fd_order'])

    def test_minimal_point_source_defaults_to_no_interface(self):
        p = C.build_params({
            'simulation_type': 'PointSource',
            'source_type': 'Gaussian',
            'M0': 0.01,
            'x0': 0.0,
            'y0': 0.5,
            'Lx': 1.0,
            'Ly': 1.0,
            'nx': 17,
            'ny': 17,
            'order': 2,
            'mode': 'II',
            'tend': 0.004,
        }, 1)
        C.validate(p)
        self.assertEqual(p['interface'], 'none')
        self.assertEqual(Src.nucleation_flag(p), 0.0)

    def test_interface_dynamic_rupture_legacy_fric_law(self):
        p = self._base_params({'fric_law': 'RS', 'simulation_type': 'DynamicRupture'})
        C.validate(p)
        self.assertEqual(p['interface'], 'dynamic_rupture')
        self.assertEqual(p['fric_law'], 'RS')

    def test_boundary_names_map_to_legacy_coefficients(self):
        p = self._base_params({
            'boundary_x_left': 'absorbing',
            'boundary_x_right': 'absorbing',
            'boundary_y_surface': 'free',
            'boundary_y_depth': 'absorbing',
        })
        C.validate(p)
        self.assertEqual(p['r_l_0'], 0.0)
        self.assertEqual(p['r_r_0'], 0.0)
        self.assertEqual(p['r_l_2'], 1.0)
        self.assertEqual(p['r_r_2'], 1.0)
        self.assertEqual(p['r_l_3'], 0.0)
        self.assertEqual(p['r_r_3'], 0.0)

    def test_resolution_first_geometry_derives_grid_counts(self):
        p = C.build_params({
            'x_left_length': 1.0,
            'x_right_length': 1.0,
            'y_length': 1.0,
            'x_left_resolution': 0.0625,
            'x_right_resolution': 0.0625,
            'y_resolution': 0.0625,
            'order': 2,
            'mode': 'II',
            'fric_law': 'SW',
            'Y0': 0.5,
            'tend': 0.004,
        }, 1)
        C.validate(p)
        self.assertEqual(p['nx_left'], 17)
        self.assertEqual(p['nx_right'], 17)
        self.assertEqual(p['nx'], 17)
        self.assertEqual(p['ny'], 17)
        self.assertAlmostEqual(p['dx'], 0.0625)
        self.assertAlmostEqual(p['dy'], 0.0625)

    def test_geometry_validation_accepts_asymmetric_elastic_x(self):
        p = C.build_params({
            'x_left_length': 1.0,
            'x_right_length': 1.2,
            'y_length': 1.0,
            'x_left_resolution': 0.0625,
            'x_right_resolution': 0.075,
            'y_resolution': 0.0625,
            'order': 2,
            'mode': 'II',
            'fric_law': 'SW',
            'Y0': 0.5,
            'tend': 0.004,
        }, 1)
        C.validate(p)
        self.assertTrue(p['asymmetric_x'])
        self.assertEqual(p['nx_left'], 17)
        self.assertEqual(p['nx_right'], 17)
        self.assertAlmostEqual(p['dx_left'], 0.0625)
        self.assertAlmostEqual(p['dx_right'], 0.075)

    def test_asymmetric_auto_dt_uses_smallest_grid_spacing(self):
        p = C.build_params({
            'x_left_length': 1.0,
            'x_right_length': 0.6,
            'y_length': 1.0,
            'x_left_resolution': 0.1,
            'x_right_resolution': 0.05,
            'y_resolution': 0.1,
            'order': 2,
            'cfl': 0.5,
            'tend': 0.1,
        }, 1)
        expected = 0.5 / np.sqrt(p['cp']**2 + p['cs']**2) * 0.05
        self.assertAlmostEqual(p['dt'], expected)

        short = C.build_params({
            'Lx': 1.0,
            'Ly': 1.0,
            'nx': 17,
            'ny': 17,
            'order': 2,
            'tend': 1.0e-9,
        }, 1)
        self.assertEqual(short['nt'], 1)

    def test_geometry_validation_checks_right_grid_minimum(self):
        p = C.build_params({
            'fd_type': 'upwind_drp',
            'fd_order': 7,
            'order': 7,
            'x_left_length': 1.6,
            'x_right_length': 0.8,
            'y_length': 1.6,
            'nx_left': 17,
            'nx_right': 9,
            'ny': 17,
            'tend': 0.004,
        }, 1)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

    def test_geometry_validation_accepts_asymmetric_q(self):
        p = C.build_params({
            'x_left_length': 1.0,
            'x_right_length': 1.2,
            'y_length': 1.0,
            'x_left_resolution': 0.0625,
            'x_right_resolution': 0.075,
            'y_resolution': 0.0625,
            'order': 2,
            'mode': 'II',
            'fric_law': 'SW',
            'Y0': 0.5,
            'response': 'constant-Q',
            'Qp': 120.0,
            'Qs': 80.0,
            'tend': 0.004,
        }, 1)
        C.validate(p)
        self.assertTrue(p['asymmetric_x'])
        self.assertEqual(Q.q_memory_shape(p, 'left')[:2], (17, 17))
        self.assertEqual(Q.q_memory_shape(p, 'right')[:2], (17, 17))

    def test_side_specific_y_aliases_require_a_conforming_interface_grid(self):
        p = C.build_params({
            'y_left_length': 1.0,
            'y_right_length': 1.0,
            'y_left_resolution': 0.0625,
            'y_right_resolution': 0.0625,
            'ny_left': 17,
            'ny_right': 17,
            'order': 2,
            'tend': 0.004,
        }, 1)
        C.validate(p)
        self.assertEqual(p['ny'], 17)
        self.assertEqual(p['ny_left'], 17)
        self.assertEqual(p['ny_right'], 17)
        self.assertAlmostEqual(p['y_left_resolution'], p['y_right_resolution'])

        bad = C.build_params({
            'y_left_length': 1.0,
            'y_right_length': 1.2,
            'y_left_resolution': 0.0625,
            'y_right_resolution': 0.075,
            'order': 2,
            'tend': 0.004,
        }, 1)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(bad)

    def test_streaming_requires_hdf5_output_format(self):
        p = self._base_params({'output_streaming': True, 'output_format': 'npz'})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

    def test_station_output_validation(self):
        p = self._base_params({'output_mode': 'stations'})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

        p = self._base_params({'output_mode': 'bad'})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

        p = self._base_params({'station_stride': 0})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

        p = self._base_params({'station_interpolation': 'bilinear'})
        C.validate(p)

    def test_subdomain_output_window(self):
        p = self._base_params({
            'Lx': 1.0,
            'Ly': 1.0,
            'nx': 17,
            'ny': 17,
            'output_mode': 'subdomain',
            'output_xlim': '-0.5,0.5',
            'output_ylim': '0.25,0.75',
        })
        C.validate(p)
        X_l, _, X_r, Y_r, _ = D.init_domains(p)
        window = OW.build_output_window(p, X_l, X_r, Y_r)
        OW.annotate_params(p, window)

        self.assertTrue(window.enabled)
        self.assertEqual(window.x_l[0], -0.5)
        self.assertEqual(window.x_l[-1], 0.0)
        self.assertEqual(window.x_r[0], 0.0)
        self.assertEqual(window.x_r[-1], 0.5)
        self.assertEqual(window.y[0], 0.25)
        self.assertEqual(window.y[-1], 0.75)
        self.assertEqual(window.nx_l, 9)
        self.assertEqual(window.nx_r, 9)
        self.assertEqual(window.ny, 9)
        self.assertEqual(p['output_nx_l'], 9)
        self.assertEqual(p['output_nx_r'], 9)
        self.assertEqual(p['output_ny'], 9)

    def test_pml_profile_builder(self):
        p = self._base_params({
            'absorbing_method': 'pml',
            'pml_width': 4,
            'pml_profile_order': 3,
            'pml_reflection_target': 1e-6,
            'pml_apply_x': True,
            'pml_apply_y_bottom': False,
            'pml_apply_y_top': True,
        })
        C.validate(p)
        pml = PML.build_pml_state(p)

        self.assertTrue(pml.enabled)
        self.assertEqual(pml.sigma_x_l.shape, (p['nx'],))
        self.assertEqual(pml.sigma_x_r.shape, (p['nx'],))
        self.assertEqual(pml.sigma_y.shape, (p['ny'],))
        self.assertEqual(pml.aux_l.shape, (p['nx'], p['ny'], 2 * p['nf']))
        self.assertEqual(pml.aux_r.shape, (p['nx'], p['ny'], 2 * p['nf']))
        self.assertGreater(pml.sigma_x_l[0], pml.sigma_x_l[3])
        self.assertEqual(pml.sigma_x_l[4], 0.0)
        self.assertEqual(pml.sigma_x_r[-5], 0.0)
        self.assertGreater(pml.sigma_x_r[-1], pml.sigma_x_r[-4])
        self.assertEqual(pml.sigma_y[0], 0.0)
        self.assertEqual(pml.sigma_y[-5], 0.0)
        self.assertGreater(pml.sigma_y[-1], pml.sigma_y[-4])
        self.assertTrue(np.isfinite(pml.aux_l).all())
        self.assertTrue(np.isfinite(pml.aux_r).all())

    def test_independent_pml_side_names(self):
        p = self._base_params({
            'absorbing_method': 'pml',
            'pml_width': 4,
            'pml_x_left': True,
            'pml_x_right': False,
            'pml_y_surface': True,
            'pml_y_depth': False,
        })
        C.validate(p)
        pml = PML.build_pml_state(p)
        self.assertTrue(np.any(pml.sigma_x_l > 0.0))
        self.assertTrue(np.all(pml.sigma_x_r == 0.0))
        self.assertGreater(pml.sigma_y[0], pml.sigma_y[3])
        self.assertEqual(pml.sigma_y[-1], 0.0)

    def test_pml_validation_rejects_too_wide_layer(self):
        p = self._base_params({
            'absorbing_method': 'pml',
            'pml_width': 14,
            'pml_apply_x': False,
            'pml_apply_y_bottom': True,
            'pml_apply_y_top': True,
        })
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                C.validate(p)

    def test_domain_fault_and_source_shapes(self):
        p = self._base_params()
        C.validate(p)

        grid = M.GridSpec.from_params(p)
        material = M.Material.from_params(p)
        boundaries = M.BoundaryCoefficients.from_params(p)
        source_spec = Src.build_source_spec(p)

        self.assertEqual(grid.nx, 17)
        self.assertEqual(grid.nf, 5)
        self.assertEqual(grid.fd_type, 'central')
        self.assertEqual(grid.sbp_family, 'diagonal')
        self.assertEqual(grid.fd_type_code, FD.FD_CENTRAL_CODE)
        self.assertEqual(grid.sbp_family_code, FD.SBP_DIAGONAL_CODE)
        self.assertEqual(grid.fd_order, 2)
        self.assertGreater(material.mu, 0.0)
        self.assertTrue(boundaries.left.flags.c_contiguous)
        self.assertTrue(boundaries.right.flags.c_contiguous)

        X_l, Y_l, X_r, Y_r, Y_fault = D.init_domains(p)
        slip, psi, friction_parameters, fault_output0 = Fault.init_fault_state(p, Y_fault)
        source = Src.build_source_arrays(p)

        self.assertEqual(X_l.shape, (17, 17))
        self.assertEqual(Y_l.shape, (17, 17))
        self.assertEqual(X_r.shape, (17, 17))
        self.assertEqual(Y_r.shape, (17, 17))
        self.assertEqual(Y_fault.shape, (17, 1))
        self.assertEqual(slip.shape, (17,))
        self.assertEqual(psi.shape, (17,))
        self.assertEqual(friction_parameters.shape, (12, 17))
        self.assertEqual(fault_output0.shape, (17, 6))
        self.assertEqual(source[5].shape, (5,))
        self.assertEqual(source[6], 0)
        self.assertEqual(source_spec.moment_tensor.shape, (5,))
        self.assertEqual(source_spec.type_flag, 0)
        self.assertTrue(np.isfinite(friction_parameters).all())

    def test_station_spec_parses_and_samples_nearest(self):
        p = self._base_params()
        X_l, _, X_r, Y_r, _ = D.init_domains(p)
        with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
            f.write('name,side,x,y,component\n')
            f.write('L0,left,-0.5,0.5,all\n')
            f.write('R0,right,0.5,0.5,all\n')
            station_path = f.name
        try:
            p = self._base_params({
                'output_mode': 'stations',
                'station_file': station_path,
                'station_stride': 2,
            })
            C.validate(p)
            spec = Stations.build_station_spec(p, X_l, X_r, Y_r)
        finally:
            os.remove(station_path)

        self.assertEqual(spec.n_stations, 2)
        self.assertEqual(spec.n_samples, Stations.station_sample_count(p['nt'], 2))
        F_l = np.zeros((p['nx'], p['ny'], p['nf']))
        F_r = np.ones((p['nx'], p['ny'], p['nf']))
        frame = Stations.sample_stations_nearest(F_l, F_r, spec)
        np.testing.assert_allclose(frame[0], np.zeros(p['nf']))
        np.testing.assert_allclose(frame[1], np.ones(p['nf']))

    def test_station_spec_samples_bilinear_linear_field(self):
        p = self._base_params({
            'x_left_length': 1.0,
            'x_right_length': 0.75,
            'y_length': 1.0,
            'x_left_resolution': 0.0625,
            'x_right_resolution': 0.0625,
            'y_resolution': 0.0625,
        })
        X_l, Y_l, X_r, Y_r, _ = D.init_domains(p)
        with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
            f.write('name,side,x,y,component\n')
            f.write('L0,left,-0.53,0.47,all\n')
            f.write('R0,right,0.38,0.61,all\n')
            station_path = f.name
        try:
            p['output_mode'] = 'stations'
            p['station_file'] = station_path
            p['station_interpolation'] = 'bilinear'
            spec = Stations.build_station_spec(p, X_l, X_r, Y_r)
        finally:
            os.remove(station_path)

        F_l = np.empty((*X_l.shape, p['nf']))
        F_r = np.empty((*X_r.shape, p['nf']))
        for field in range(p['nf']):
            F_l[:, :, field] = (field + 1.0) * X_l + 2.0 * Y_l
            F_r[:, :, field] = (field + 1.0) * X_r + 2.0 * Y_r

        frame = Stations.sample_stations(F_l, F_r, spec, 'bilinear')
        for station, (x_value, y_value) in enumerate(((-0.53, 0.47), (0.38, 0.61))):
            expected = np.array([
                (field + 1.0) * x_value + 2.0 * y_value
                for field in range(p['nf'])
            ])
            np.testing.assert_allclose(frame[station], expected, rtol=1e-6, atol=1e-6)

    def test_mode_iii_cosine_source_spec(self):
        p = self._base_params({
            'mode': 'III',
            'source_type': 'CosineDoubleCoupled',
            'simulation_type': 'PointSource',
            'M0': 1.0,
        })
        source = Src.build_source_spec(p)
        self.assertEqual(source.moment_tensor.shape, (3,))
        self.assertEqual(source.type_flag, 1)
        np.testing.assert_allclose(source.moment_tensor, np.array([0.0, 0.0, 1.0]))
        self.assertEqual(source.moment, 1.0)

    def test_output_writer_archive_contract(self):
        p = self._base_params()
        run_id = C.make_run_id(p)

        nx = p['nx']
        ny = p['ny']
        nf = p['nf']
        nt = p['nt']
        n_snap = 1

        X_l, _, X_r, Y_r, Y_fault = D.init_domains(p)
        _, _, friction_parameters, _ = Fault.init_fault_state(p, Y_fault)

        DomainOutput_l = np.zeros((nx, ny, n_snap, nf), dtype=np.float32)
        DomainOutput_r = np.zeros((nx, ny, n_snap, nf), dtype=np.float32)
        snap_times = np.array([p['dt']], dtype=np.float64)
        FaultOutput = np.zeros((ny, nt, 6), dtype=np.float32)
        step_time_compute = np.ones(nt, dtype=np.float64)
        step_time_total = np.ones(nt, dtype=np.float64) * 2.0

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, f"{p['output_prefix']}_{run_id}.npz")
            timing_file = O.save_outputs(
                out_file, p, run_id, 3.0, step_time_compute, step_time_total,
                DomainOutput_l, DomainOutput_r, snap_times, FaultOutput,
                friction_parameters, X_l, X_r, Y_r)

            self.assertTrue(os.path.isfile(out_file))
            self.assertTrue(os.path.isfile(timing_file))
            self.assertEqual(os.path.basename(os.path.dirname(timing_file)), 'timing')

            with np.load(out_file) as data:
                self.assertEqual(data['DomainOutput_l'].shape, (nx, ny, n_snap, nf))
                self.assertEqual(data['FaultOutput'].shape, (ny, nt, 6))
                self.assertEqual(data['friction_parameters'].shape, (12, ny))
                metadata = json.loads(str(data['metadata']))
                self.assertEqual(metadata['run_id'], run_id)

    def test_output_writer_can_disable_timing_archive(self):
        p = self._base_params({'output_timing': False})
        run_id = C.make_run_id(p)
        nx = p['nx']
        ny = p['ny']
        nf = p['nf']
        nt = p['nt']
        X_l, _, X_r, Y_r, Y_fault = D.init_domains(p)
        _, _, friction_parameters, _ = Fault.init_fault_state(p, Y_fault)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, f"{p['output_prefix']}_{run_id}.npz")
            timing_file = O.save_outputs(
                out_file, p, run_id, 1.0,
                np.ones(nt), np.ones(nt),
                np.zeros((nx, ny, 1, nf), dtype=np.float32),
                np.zeros((nx, ny, 1, nf), dtype=np.float32),
                np.array([p['dt']]),
                np.zeros((ny, nt, 6), dtype=np.float32),
                friction_parameters, X_l, X_r, Y_r)

            self.assertIsNone(timing_file)
            self.assertTrue(os.path.isfile(out_file))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, 'timing')))

    @unittest.skipIf(h5py is None, "h5py is not installed")
    def test_hdf5_stream_writer_archive_contract(self):
        p = self._base_params({
            'output_format': 'hdf5',
            'output_compression': 'uncompressed',
            'output_streaming': True,
        })
        C.validate(p)
        run_id = C.make_run_id(p)

        nx = p['nx']
        ny = p['ny']
        nf = p['nf']
        nt = p['nt']
        n_snap = 1

        X_l, _, X_r, Y_r, Y_fault = D.init_domains(p)
        slip, psi, friction_parameters, fault_output0 = Fault.init_fault_state(p, Y_fault)
        F_l = np.zeros((nx, ny, nf), dtype=np.float64)
        F_r = np.ones((nx, ny, nf), dtype=np.float64)
        step_time_compute = np.ones(nt, dtype=np.float64)
        step_time_total = np.ones(nt, dtype=np.float64) * 2.0

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, f"{p['output_prefix']}_{run_id}.h5")
            writer = O.Hdf5StreamWriter(
                out_file, p, run_id, X_l, X_r, Y_r, friction_parameters, n_snap)
            writer.write_fault_step(0, fault_output0, slip, psi)
            writer.write_domain_snapshot(0, F_l, F_r, p['dt'])
            timing_file = writer.finalize(3.0, step_time_compute, step_time_total)

            self.assertTrue(os.path.isfile(out_file))
            self.assertTrue(os.path.isfile(timing_file))
            self.assertEqual(os.path.basename(os.path.dirname(timing_file)), 'timing')
            with h5py.File(out_file, 'r') as data:
                self.assertEqual(data['DomainOutput_l'].shape, (nx, ny, n_snap, nf))
                self.assertEqual(data['DomainOutput_r'].shape, (nx, ny, n_snap, nf))
                self.assertEqual(data['FaultOutput'].shape, (ny, nt, 6))
                metadata = json.loads(data.attrs['metadata'])
                self.assertEqual(metadata['run_id'], run_id)

    @unittest.skipIf(h5py is None, "h5py is not installed")
    def test_hdf5_stream_writer_station_contract(self):
        with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
            f.write('name,side,x,y,component\n')
            f.write('L0,left,-0.5,0.5,all\n')
            station_path = f.name
        try:
            p = self._base_params({
                'output_format': 'hdf5',
                'output_compression': 'uncompressed',
                'output_streaming': True,
                'output_mode': 'stations',
                'station_file': station_path,
            })
            C.validate(p)
            run_id = C.make_run_id(p)

            nx = p['nx']
            ny = p['ny']
            nf = p['nf']
            nt = p['nt']
            X_l, _, X_r, Y_r, Y_fault = D.init_domains(p)
            slip, psi, friction_parameters, fault_output0 = Fault.init_fault_state(p, Y_fault)
            station_spec = Stations.build_station_spec(p, X_l, X_r, Y_r)
            frame = np.ones((station_spec.n_stations, nf), dtype=np.float32)
            step_time_compute = np.ones(nt, dtype=np.float64)
            step_time_total = np.ones(nt, dtype=np.float64) * 2.0

            with tempfile.TemporaryDirectory() as tmpdir:
                out_file = os.path.join(tmpdir, f"{p['output_prefix']}_{run_id}.h5")
                writer = O.Hdf5StreamWriter(
                    out_file, p, run_id, X_l, X_r, Y_r, friction_parameters, 1,
                    station_spec=station_spec)
                writer.write_fault_step(0, fault_output0, slip, psi)
                writer.write_station_step(0, frame, p['dt'])
                writer.write_domain_snapshot(
                    0, np.zeros((nx, ny, nf)), np.zeros((nx, ny, nf)), p['dt'])
                writer.finalize(3.0, step_time_compute, step_time_total)

                with h5py.File(out_file, 'r') as data:
                    self.assertNotIn('DomainOutput_l', data)
                    self.assertIn('FaultOutput', data)
                    self.assertEqual(data['StationOutput'].shape, (1, nt, nf))
                    np.testing.assert_allclose(data['StationOutput'][:, 0, :], frame)
                    metadata = json.loads(data.attrs['metadata'])
                    self.assertEqual(metadata['n_stations'], 1)
        finally:
            os.remove(station_path)


if __name__ == '__main__':
    unittest.main()
