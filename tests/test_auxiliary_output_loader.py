import json
import os
import sys
import tempfile
import unittest

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUX = os.path.join(ROOT, 'auxiliary')
if AUX not in sys.path:
    sys.path.insert(0, AUX)

from output_loader import load_metadata, load_output


class AuxiliaryOutputLoaderTests(unittest.TestCase):
    def test_load_npz_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'case.npz')
            np.savez(
                path,
                DomainOutput_l=np.zeros((2, 3, 1, 5), dtype=np.float32),
                metadata=json.dumps({'run_id': 'npz_case'}),
            )

            data = load_output(path)
            try:
                self.assertIn('DomainOutput_l', data.files)
                self.assertEqual(data['DomainOutput_l'].shape, (2, 3, 1, 5))
                self.assertEqual(load_metadata(data)['run_id'], 'npz_case')
            finally:
                data.close()

    def test_load_hdf5_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'case.h5')
            with h5py.File(path, 'w') as h5:
                h5.create_dataset(
                    'DomainOutput_l',
                    data=np.zeros((2, 3, 1, 5), dtype=np.float32),
                )
                h5.attrs['metadata'] = json.dumps({'run_id': 'h5_case'})

            data = load_output(path)
            self.assertIn('DomainOutput_l', data.files)
            self.assertEqual(data['DomainOutput_l'].shape, (2, 3, 1, 5))
            self.assertEqual(load_metadata(data)['run_id'], 'h5_case')


if __name__ == '__main__':
    unittest.main()
