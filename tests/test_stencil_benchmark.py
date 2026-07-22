import argparse
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

SCRIPT = os.path.join(ROOT, 'auxiliary', 'stencil_benchmark.py')
SPEC = importlib.util.spec_from_file_location('stencil_benchmark', SCRIPT)
stencil_benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stencil_benchmark)


class StencilBenchmarkTests(unittest.TestCase):
    def _base_input(self, directory):
        path = os.path.join(directory, 'base.in')
        with open(path, 'w') as f:
            f.write('\n'.join([
                'output_prefix = base',
                'output_format = npz',
                'output_compression = uncompressed',
                'output_streaming = false',
                'absorbing_method = sat',
                'fd_type = central',
                'sbp_family = diagonal',
                'fd_order = 6',
                'order = 6',
                'Lx = 1.6',
                'Ly = 1.6',
                'nx = 17',
                'ny = 17',
                'dt = 0.001',
                'tend = 0.001',
                'iplot = 1',
                'mode = II',
                'fric_law = SW',
                'Y0 = 0.8',
                'M0 = 0.0',
            ]))
        return path

    def _write_fake_timing(self, output_file, fd_type='central'):
        timing_file = stencil_benchmark.timing_path_for_output(output_file)
        os.makedirs(os.path.dirname(timing_file), exist_ok=True)
        metadata = {
            'run_id': 'abcdef12',
            'output_prefix': f'bench_{fd_type}',
            'nx': 17,
            'ny': 17,
            'nt': 2,
            'dt': 0.001,
            'wall_time_s': 0.25,
            'mean_step_compute_ms': 1.0,
            'mean_step_total_ms': 1.2,
            'numba_threads': 1,
        }
        compute = np.array([0.001, 0.002], dtype=np.float64)
        total = np.array([0.0012, 0.0022], dtype=np.float64)
        np.savez(
            timing_file,
            step_time_compute=compute,
            step_time_total=total,
            step_time_overhead=total - compute,
            metadata=json.dumps(metadata),
        )
        return timing_file

    def test_parse_case_accepts_enabled_orders(self):
        self.assertEqual(stencil_benchmark.parse_case('upwind_drp:6'), ('upwind_drp', 6))

    def test_timing_path_uses_timing_subdirectory(self):
        path = stencil_benchmark.timing_path_for_output('/tmp/output/run.npz')
        self.assertEqual(path, '/tmp/output/timing/run_timing.npz')

    def test_parse_case_rejects_invalid_orders(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            stencil_benchmark.parse_case('central:5')

    def test_write_case_input_overrides_stencil_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._base_input(tmp)
            case_path = os.path.join(tmp, 'case.in')
            stencil_benchmark.write_case_input(
                base,
                case_path,
                'upwind',
                7,
                {'output_prefix': 'bench', 'tend': '0.002', 'output_streaming': 'false'},
            )
            values = stencil_benchmark.read_key_values(case_path)

            self.assertEqual(values['output_prefix'], 'bench_upwind_o7')
            self.assertEqual(values['fd_type'], 'upwind')
            self.assertEqual(values['fd_order'], '7')
            self.assertEqual(values['order'], '7')
            self.assertEqual(values['absorbing_method'], 'sat')
            self.assertEqual(values['tend'], '0.002')

    def test_report_writers_emit_csv_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{
                'fd_type': 'central',
                'fd_order': 6,
                'run_id': 'abcdef12',
                'nx': 17,
                'ny': 17,
                'nt': 2,
                'dt': 0.001,
                'wall_time_s': 0.25,
                'absorbing_method': 'sat',
                'mean_step_compute_ms': 1.5,
                'median_step_compute_ms': 1.5,
                'max_step_compute_ms': 2.0,
                'mean_step_total_ms': 1.7,
                'mean_step_overhead_ms': 0.2,
                'numba_threads': 1,
                'output_file': os.path.join(tmp, 'output.npz'),
                'timing_file': os.path.join(tmp, 'output_timing.npz'),
            }]
            csv_path = os.path.join(tmp, 'report.csv')
            md_path = os.path.join(tmp, 'report.md')
            stencil_benchmark.write_csv(rows, csv_path)
            stencil_benchmark.write_markdown(rows, md_path, 'base.in')

            with open(csv_path) as f:
                self.assertIn('fd_type,fd_order', f.readline())
            with open(md_path) as f:
                content = f.read()
            self.assertIn('Stencil Benchmark Report', content)
            self.assertIn('| central | 6 | sat | 17x17 |', content)

    def test_write_case_input_accepts_pml_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._base_input(tmp)
            case_path = os.path.join(tmp, 'case_pml.in')
            stencil_benchmark.write_case_input(
                base,
                case_path,
                'central',
                2,
                {
                    'output_prefix': 'bench',
                    'absorbing_method': 'pml',
                    'pml_width': '4',
                    'pml_apply_y_bottom': 'true',
                },
            )
            values = stencil_benchmark.read_key_values(case_path)

            self.assertEqual(values['absorbing_method'], 'pml')
            self.assertEqual(values['pml_width'], '4')
            self.assertEqual(values['pml_apply_y_bottom'], 'true')

    def test_main_runs_mocked_case_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._base_input(tmp)
            output_dir = os.path.join(tmp, 'output')
            output_file = os.path.join(output_dir, 'bench_central_o6_abcdef12.npz')
            self._write_fake_timing(output_file)
            csv_path = os.path.join(tmp, 'bench.csv')
            md_path = os.path.join(tmp, 'bench.md')

            with mock.patch.object(stencil_benchmark.Sim, 'run_sim', return_value=output_file):
                code = stencil_benchmark.main([
                    base,
                    '--case', 'central:6',
                    '--csv', csv_path,
                    '--md', md_path,
                    '--quiet',
                ], root_dir=tmp)

            self.assertEqual(code, 0)
            self.assertTrue(os.path.isfile(csv_path))
            self.assertTrue(os.path.isfile(md_path))


if __name__ == '__main__':
    unittest.main()
