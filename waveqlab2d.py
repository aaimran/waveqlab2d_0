#!/usr/bin/env python3
"""
2D dynamic rupture simulation runner - Numba edition.

Usage:
    python3 waveqlab2d.py input/SW_100m.in [-np 4]
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_ROOT, 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import cli_2d


def main():
    return cli_2d.main(root_dir=_ROOT)


if __name__ == '__main__':
    sys.exit(main())
