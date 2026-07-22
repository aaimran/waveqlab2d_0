"""Compact coefficient tables for the CPU central SBP operator.

Tables are stored as pure NumPy data (no Numba).  That matters for the MPS
backend: after ``torch.device("mps")`` is first used, Numba OpenMP kernels
(``sbp_dx_2d`` with ``parallel=True``) can segfault on macOS.  Host-side
coefficient lookup must therefore never invoke Numba after Metal is live.

Values match ``kernels.sbp_central.sbp_dx_2d`` applied to the identity on a
minimal grid for each supported order (2, 4, 6).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# (closure_rows, closure_width, radius, min_grid_size)
_SHAPES = {
    2: (1, 2, 1, 5),
    4: (4, 6, 2, 9),
    6: (8, 11, 3, 17),
}

# Pre-extracted from sbp_dx_2d (order, identity, spacing=1).
_TABLES = {
    2: (
        np.array([[-1.0, 1.0]], dtype=np.float64),
        np.array([-0.5, 0.0, 0.5], dtype=np.float64),
    ),
    4: (
        np.array(
            [
                [
                    -1.411764705882353,
                    1.7352941176470589,
                    -0.23529411764705882,
                    -0.08823529411764706,
                    0.0,
                    0.0,
                ],
                [-0.5, 0.0, 0.5, 0.0, 0.0, 0.0],
                [
                    0.09302325581395349,
                    -0.686046511627907,
                    0.0,
                    0.686046511627907,
                    -0.09302325581395349,
                    0.0,
                ],
                [
                    0.030612244897959183,
                    0.0,
                    -0.6020408163265306,
                    0.0,
                    0.6530612244897959,
                    -0.08163265306122448,
                ],
            ],
            dtype=np.float64,
        ),
        np.array(
            [
                0.083333333333333,
                -0.666666666666667,
                0.0,
                0.666666666666667,
                -0.083333333333333,
            ],
            dtype=np.float64,
        ),
    ),
    6: (
        np.array(
            [
                [
                    -1.694834962162858,
                    2.245634824947698,
                    -0.055649692295628,
                    -0.670383570370653,
                    -0.188774952148393,
                    0.55213503282991,
                    -0.188126680800077,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                [
                    -0.434411786832708,
                    0.0,
                    0.107043134706685,
                    0.420172642668695,
                    0.119957288069806,
                    -0.328691543801578,
                    0.122487487014485,
                    -0.006557221825386,
                    0.0,
                    0.0,
                    0.0,
                ],
                [
                    0.063307644169533,
                    -0.629491308812471,
                    0.0,
                    0.809935419586724,
                    -0.699016381364484,
                    0.850345731199969,
                    -0.50958965296529,
                    0.114508548186019,
                    0.0,
                    0.0,
                    0.0,
                ],
                [
                    0.110198643174386,
                    -0.357041083340051,
                    -0.117033418681039,
                    0.0,
                    0.120870009174558,
                    0.349168902725368,
                    -0.104924741749615,
                    -0.001238311303608,
                    0.0,
                    0.0,
                    0.0,
                ],
                [
                    0.133544619364965,
                    -0.438678347579289,
                    0.43468634117384,
                    -0.520172867814934,
                    0.0,
                    0.049912002176267,
                    0.504693510958978,
                    -0.163985258279827,
                    0.0,
                    0.0,
                    0.0,
                ],
                [
                    -0.127754693486067,
                    0.393149407857401,
                    -0.172955234680916,
                    -0.491489487857764,
                    -0.016325050231672,
                    0.0,
                    0.428167552785852,
                    -0.025864364383975,
                    0.013071869997141,
                    0.0,
                    0.0,
                ],
                [
                    0.060008241515128,
                    -0.201971348965594,
                    0.142885356631256,
                    0.203603636754774,
                    -0.227565385120003,
                    -0.590259111130048,
                    0.0,
                    0.757462553894374,
                    -0.162184436527372,
                    0.018020492947486,
                    0.0,
                ],
                [
                    0.0,
                    0.009910488565285,
                    -0.029429452176588,
                    0.002202493355677,
                    0.067773581604826,
                    0.03268194572669,
                    -0.694285851935105,
                    0.0,
                    0.743286642396343,
                    -0.148657328479269,
                    0.016517480942141,
                ],
            ],
            dtype=np.float64,
        ),
        np.array(
            [
                -0.016666666666667,
                0.15,
                -0.75,
                0.0,
                0.75,
                -0.15,
                0.016666666666667,
            ],
            dtype=np.float64,
        ),
    ),
}


@lru_cache(maxsize=3)
def central_tables(order):
    """Return left closure and centered interior tables for one SBP order.

    Returns
    -------
    closure : ndarray, shape (closure_rows, closure_width)
    interior : ndarray, shape (2 * radius + 1,)
    closure_rows, closure_width, radius : int
    """
    try:
        closure_rows, closure_width, radius, _size = _SHAPES[int(order)]
        closure, interior = _TABLES[int(order)]
    except KeyError as exc:
        raise ValueError(f"unsupported central SBP order {order}") from exc

    return (
        np.ascontiguousarray(closure, dtype=np.float64),
        np.ascontiguousarray(interior, dtype=np.float64),
        closure_rows,
        closure_width,
        radius,
    )


def boundary_norm_factor(order):
    """Return the dimensionless diagonal-norm boundary weight h11 / spacing."""
    if int(order) == 2:
        return 0.5
    if int(order) == 4:
        return 17.0 / 48.0
    if int(order) == 6:
        return 13649.0 / 43200.0
    raise ValueError(f"unsupported central SBP order {order}")
