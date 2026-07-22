"""Source and mode flag preparation for the simulation runner."""

from models_2d import SourceSpec


def build_source_spec(p):
    """Return a typed Python-side source specification."""
    return SourceSpec.from_params(p)


def build_source_arrays(p):
    """Return source scalars, source moment array, and source type flag."""
    spec = build_source_spec(p)
    return (
        spec.x0,
        spec.y0,
        spec.t0,
        spec.duration,
        spec.moment,
        spec.moment_tensor,
        spec.type_flag,
    )


def nucleation_flag(p):
    """Return the Numba scalar flag for dynamic rupture nucleation."""
    sim_type = p.get('simulation_type', 'DynamicRupture').upper()
    return 1.0 if sim_type in ('DYNAMICRUPTURE', 'BOTH') else 0.0
