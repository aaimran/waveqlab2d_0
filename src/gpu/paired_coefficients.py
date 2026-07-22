"""GPU-ready views of the production upwind and upwind-DRP SBP tables."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def _coefficient_source(fd_type):
    if fd_type == "upwind":
        from kernels.sbp_upwind_coefficients import COEFFICIENTS
    elif fd_type == "upwind_drp":
        from kernels.sbp_upwind_drp_coefficients import COEFFICIENTS
    else:
        raise ValueError(f"unsupported paired finite-difference family {fd_type}")
    return COEFFICIENTS


def _boundary_rows(rows):
    starts = np.asarray([start - 1 for start, _ in rows], dtype=np.int32)
    widths = np.asarray([len(coeffs) for _, coeffs in rows], dtype=np.int32)
    max_width = max(widths)
    coefficients = np.zeros((len(rows), max_width), dtype=np.float64)
    for row, (_, values) in enumerate(rows):
        coefficients[row, :len(values)] = values
    return (
        np.ascontiguousarray(starts),
        np.ascontiguousarray(widths),
        np.ascontiguousarray(coefficients),
    )


@lru_cache(maxsize=16)
def paired_tables(fd_type, order):
    data = _coefficient_source(fd_type)[int(order)]
    operators = []
    for side in ("plus", "minus"):
        left = _boundary_rows(data[f"left_{side}"])
        right = _boundary_rows(data[f"right_{side}"])
        operators.append((
            *left,
            *right,
            np.ascontiguousarray(data[f"lower_{side}"], dtype=np.float64),
            float(data[f"central_{side}"]),
            np.ascontiguousarray(data[f"upper_{side}"], dtype=np.float64),
        ))
    return tuple(operators), float(data["weights"][0])
