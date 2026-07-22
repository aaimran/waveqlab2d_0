import contextlib
import io
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import cli_2d


class CliTests(unittest.TestCase):
    def test_missing_input_returns_error_code(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = os.path.join(tmpdir, 'missing.in')
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                code = cli_2d.main([missing], root_dir=tmpdir)
            self.assertEqual(code, 1)
            self.assertIn('ERROR: input file not found', stdout.getvalue())


if __name__ == '__main__':
    unittest.main()

