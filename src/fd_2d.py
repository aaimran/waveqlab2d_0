"""Finite-difference family metadata for WaveQLab 2D."""

FD_CENTRAL = 'central'
FD_UPWIND = 'upwind'
FD_UPWIND_DRP = 'upwind_drp'

SBP_DIAGONAL = 'diagonal'

FD_CENTRAL_CODE = 0
FD_UPWIND_CODE = 1
FD_UPWIND_DRP_CODE = 2

SBP_DIAGONAL_CODE = 0

IMPLEMENTED_FD_TYPES = (FD_CENTRAL, FD_UPWIND, FD_UPWIND_DRP)
PLANNED_FD_TYPES = (FD_CENTRAL, FD_UPWIND, FD_UPWIND_DRP)

IMPLEMENTED_SBP_FAMILIES = (SBP_DIAGONAL,)
PLANNED_SBP_FAMILIES = (SBP_DIAGONAL,)

IMPLEMENTED_FD_ORDERS = {
    FD_CENTRAL: (2, 4, 6),
    FD_UPWIND: (4, 5, 6, 7),
    FD_UPWIND_DRP: (4, 5, 6, 7),
}

PRODUCTION_FD_ORDERS = {
    FD_CENTRAL: (2, 4, 6),
    FD_UPWIND: (4, 5, 6, 7),
    FD_UPWIND_DRP: (4, 5, 6, 7),
}

PLANNED_FD_ORDERS = {
    FD_CENTRAL: (2, 4, 6),
    FD_UPWIND: (4, 5, 6, 7),
    FD_UPWIND_DRP: (4, 5, 6, 7),
}

MINIMUM_GRID_SIZE = {
    (FD_CENTRAL, SBP_DIAGONAL): {
        2: 4,
        4: 8,
        6: 17,
    },
    (FD_UPWIND, SBP_DIAGONAL): {
        4: 9,
        5: 9,
        6: 13,
        7: 13,
    },
    (FD_UPWIND_DRP, SBP_DIAGONAL): {
        4: 13,
        5: 13,
        6: 17,
        7: 17,
    },
}

FD_TYPE_LABELS = {
    FD_CENTRAL: 'Central SBP',
    FD_UPWIND: 'Upwind SBP',
    FD_UPWIND_DRP: 'Upwind DRP-SBP',
}

FD_TYPE_CODES = {
    FD_CENTRAL: FD_CENTRAL_CODE,
    FD_UPWIND: FD_UPWIND_CODE,
    FD_UPWIND_DRP: FD_UPWIND_DRP_CODE,
}

SBP_FAMILY_CODES = {
    SBP_DIAGONAL: SBP_DIAGONAL_CODE,
}

COEFFICIENT_STATUS = {
    (FD_CENTRAL, SBP_DIAGONAL): {
        2: {
            'implemented': True,
            'source': 'src/kernels/sbp_central.py',
            'notes': 'Current central diagonal-norm SBP operator.',
        },
        4: {
            'implemented': True,
            'source': 'src/kernels/sbp_central.py',
            'notes': 'Current central diagonal-norm SBP operator.',
        },
        6: {
            'implemented': True,
            'source': 'src/kernels/sbp_central.py',
            'notes': 'Current central diagonal-norm SBP operator.',
        },
    },
    (FD_UPWIND, SBP_DIAGONAL): {
        4: {
            'implemented': True,
            'source': 'src/kernels/sbp_upwind.py; Mattsson2017 via SummationByPartsOperators.jl',
            'notes': 'D+/D- kernels and paired elastic-rate dispatch are implemented.',
        },
        5: {
            'implemented': True,
            'source': 'src/kernels/sbp_upwind.py; Mattsson2017 via SummationByPartsOperators.jl',
            'notes': 'D+/D- kernels and paired elastic-rate dispatch are implemented.',
        },
        6: {
            'implemented': True,
            'source': 'src/kernels/sbp_upwind.py; Mattsson2017 via SummationByPartsOperators.jl',
            'notes': 'D+/D- kernels and paired elastic-rate dispatch are implemented.',
        },
        7: {
            'implemented': True,
            'source': 'src/kernels/sbp_upwind.py; Mattsson2017 via SummationByPartsOperators.jl',
            'notes': 'D+/D- kernels and paired elastic-rate dispatch are implemented.',
        },
    },
    (FD_UPWIND_DRP, SBP_DIAGONAL): {
        4: {
            'implemented': True,
            'source': 'src/kernels/sbp_upwind_drp.py; WilliamsDuru2024 via SummationByPartsOperators.jl',
            'notes': 'DRP D+/D- kernels and paired elastic-rate dispatch are implemented.',
        },
        5: {
            'implemented': True,
            'source': 'src/kernels/sbp_upwind_drp.py; WilliamsDuru2024 via SummationByPartsOperators.jl',
            'notes': 'DRP D+/D- kernels and paired elastic-rate dispatch are implemented.',
        },
        6: {
            'implemented': True,
            'source': 'src/kernels/sbp_upwind_drp.py; WilliamsDuru2024 via SummationByPartsOperators.jl',
            'notes': 'DRP D+/D- kernels and paired elastic-rate dispatch are implemented.',
        },
        7: {
            'implemented': True,
            'source': 'src/kernels/sbp_upwind_drp.py; WilliamsDuru2024 via SummationByPartsOperators.jl',
            'notes': 'DRP D+/D- kernels and paired elastic-rate dispatch are implemented.',
        },
    },
}


def implemented_orders(fd_type):
    """Return currently runnable orders for a finite-difference family."""
    return IMPLEMENTED_FD_ORDERS.get(fd_type, ())


def planned_orders(fd_type):
    """Return the full planned order set for a finite-difference family."""
    return PLANNED_FD_ORDERS.get(fd_type, ())


def minimum_grid_size(fd_type, fd_order, sbp_family=SBP_DIAGONAL):
    """Return minimum grid points for an implemented FD/SBP operator."""
    return MINIMUM_GRID_SIZE.get((fd_type, sbp_family), {}).get(int(fd_order))


def fd_type_code(fd_type):
    """Return the integer code used for Numba-facing FD dispatch."""
    return FD_TYPE_CODES[fd_type]


def sbp_family_code(sbp_family):
    """Return the integer code used for Numba-facing SBP dispatch."""
    return SBP_FAMILY_CODES[sbp_family]


def coefficient_status(fd_type, fd_order, sbp_family=SBP_DIAGONAL):
    """Return Python-side coefficient/provenance status metadata."""
    return COEFFICIENT_STATUS.get((fd_type, sbp_family), {}).get(int(fd_order))
