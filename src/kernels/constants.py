"""Kernel constants shared by the 2D Numba solver."""

import numpy as np

FRIC_SW = np.float64(0.0)
FRIC_RS = np.float64(1.0)
FRIC_NONE = np.float64(-1.0)
FRIC_LOCKED = np.float64(-2.0)

MODE_II = np.int64(2)
MODE_III = np.int64(3)

FD_CENTRAL_CODE = np.int64(0)
FD_UPWIND_CODE = np.int64(1)
FD_UPWIND_DRP_CODE = np.int64(2)

SBP_DIAGONAL_CODE = np.int64(0)
