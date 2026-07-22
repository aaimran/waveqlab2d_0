import argparse
import importlib.util
import os
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, 'auxiliary', 'dispersion_benchmark.py')
SPEC = importlib.util.spec_from_file_location('dispersion_benchmark', SCRIPT)
dispersion_benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dispersion_benchmark)


class DispersionBenchmarkTests(unittest.TestCase):
    def test_parse_case_accepts_enabled_order(self):
        self.assertEqual(dispersion_benchmark.parse_case('central:6'), ('central', 6))

    def test_parse_case_rejects_invalid_order(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            dispersion_benchmark.parse_case('central:5')

    def test_metrics_are_finite(self):
        row = dispersion_benchmark._metrics('upwind_drp', 6, 1.0, 32)
        self.assertGreaterEqual(row['max_phase_error'], 0.0)
        self.assertGreaterEqual(row['max_dissipation_symbol'], 0.0)

    def test_main_writes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'dispersion.csv')
            md_path = os.path.join(tmp, 'dispersion.md')
            code = dispersion_benchmark.main([
                '--case', 'central:6',
                '--samples', '32',
                '--csv', csv_path,
                '--md', md_path,
            ], root_dir=tmp)

            self.assertEqual(code, 0)
            self.assertTrue(os.path.isfile(csv_path))
            self.assertTrue(os.path.isfile(md_path))
            with open(md_path) as f:
                self.assertIn('Dispersion Benchmark Report', f.read())


if __name__ == '__main__':
    unittest.main()
