import importlib.util
import os
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, 'auxiliary', 'pml_acceptance.py')
SPEC = importlib.util.spec_from_file_location('pml_acceptance', SCRIPT)
pml_acceptance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pml_acceptance)


class PmlAcceptanceTests(unittest.TestCase):
    def test_acceptance_row_flags_pass_and_memory_decision(self):
        sat = {
            'late_mean_energy': 10.0,
            'final_energy': 8.0,
            'finite_output': True,
        }
        pml = {
            'late_mean_energy': 5.0,
            'final_energy': 4.0,
            'finite_output': True,
        }
        params = {
            '_base_input': 'base.in',
            'fd_type': 'central',
            'fd_order': 6,
            'nx': 10,
            'ny': 10,
            'nt': 2,
            'nf': 5,
        }
        row = pml_acceptance.acceptance_row(
            sat, pml, params, 0.75, 0.75, memory_threshold_mib=1.0)

        self.assertTrue(row['accepted'])
        self.assertFalse(row['needs_slab_optimization'])
        self.assertAlmostEqual(row['late_energy_ratio'], 0.5)

    def test_acceptance_row_flags_review_when_threshold_fails(self):
        sat = {'late_mean_energy': 10.0, 'final_energy': 8.0, 'finite_output': True}
        pml = {'late_mean_energy': 12.0, 'final_energy': 4.0, 'finite_output': True}
        params = {
            '_base_input': 'base.in',
            'fd_type': 'central',
            'fd_order': 6,
            'nx': 10,
            'ny': 10,
            'nt': 2,
            'nf': 5,
        }
        row = pml_acceptance.acceptance_row(
            sat, pml, params, 1.0, 1.0, memory_threshold_mib=1.0)

        self.assertFalse(row['accepted'])

    def test_pml_memory_estimate_uses_both_asymmetric_blocks(self):
        params = {
            'nx': 10,
            'nx_left': 12,
            'nx_right': 8,
            'ny': 7,
            'nf': 5,
        }
        expected = (12 + 8) * 7 * (2 * 5) * 8 / (1024.0**2)
        self.assertAlmostEqual(pml_acceptance.pml_aux_memory_mib(params), expected)

    def test_report_writers(self):
        row = {
            'base_input': 'base.in',
            'fd_type': 'central',
            'fd_order': 6,
            'nx': 10,
            'ny': 10,
            'nt': 2,
            'sat_late_mean_energy': 10.0,
            'pml_late_mean_energy': 5.0,
            'late_energy_ratio': 0.5,
            'sat_final_energy': 8.0,
            'pml_final_energy': 4.0,
            'final_energy_ratio': 0.5,
            'late_ratio_threshold': 0.75,
            'final_ratio_threshold': 0.75,
            'sat_finite': True,
            'pml_finite': True,
            'pml_aux_memory_mib': 0.1,
            'memory_threshold_mib': 1.0,
            'needs_slab_optimization': False,
            'accepted': True,
        }
        sat = {'late_mean_energy': 10.0, 'final_energy': 8.0, 'output_file': 'sat.npz'}
        pml = {'late_mean_energy': 5.0, 'final_energy': 4.0, 'output_file': 'pml.npz'}
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'accept.csv')
            md_path = os.path.join(tmp, 'accept.md')
            pml_acceptance.write_csv(row, csv_path)
            pml_acceptance.write_markdown(row, sat, pml, md_path)

            with open(md_path) as f:
                self.assertIn('Verdict: **PASS**', f.read())
            self.assertTrue(os.path.isfile(csv_path))

    def test_write_case_input_accepts_physics_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, 'base.in')
            case = os.path.join(tmp, 'case.in')
            with open(base, 'w') as f:
                f.write('output_prefix = base\nmode = II\nfric_law = SW\n')

            pml_acceptance.write_case_input(
                base,
                case,
                'pml',
                'accept',
                {
                    'mode': 'III',
                    'fric_law': 'RS',
                    'source_type': 'CosineDoubleCoupled',
                    'M0': '0.1',
                    'Tau_0_SW': '0.0',
                },
            )

            values = pml_acceptance.read_key_values(case)
            self.assertEqual(values['mode'], 'III')
            self.assertEqual(values['fric_law'], 'RS')
            self.assertEqual(values['source_type'], 'CosineDoubleCoupled')
            self.assertEqual(values['M0'], '0.1')
            self.assertEqual(values['Tau_0_SW'], '0.0')


if __name__ == '__main__':
    unittest.main()
