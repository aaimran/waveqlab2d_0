"""Frequency-dependent and constant-Q model helpers."""

import json
import os
from dataclasses import dataclass

import numpy as np

RESPONSE_ELASTIC = 'elastic'
RESPONSE_CONSTANT_Q = 'constant-Q'
RESPONSE_FREQUENCY_Q = 'frequency-Q'

VALID_RESPONSES = (RESPONSE_ELASTIC, RESPONSE_CONSTANT_Q, RESPONSE_FREQUENCY_Q)
VALID_Q_STORAGE = ('conventional', 'coarse_grained')
VALID_Q_MECHANISMS = (4, 8)
VALID_Q_COEFF_SOURCES = ('builtin', 'solve', 'file')
VALID_Q_FIT_METHODS = ('least_squares',)

Q_STORAGE_CONVENTIONAL = 0
Q_STORAGE_COARSE_GRAINED = 1


@dataclass(frozen=True)
class QModel:
    enabled: bool
    response: str
    storage: str
    storage_code: int
    n_mech: int
    tau_p: np.ndarray
    weight_p: np.ndarray
    tau_s: np.ndarray
    weight_s: np.ndarray
    memory_mib: float
    coarse_grain_memory_ratio: float


def normalize_response(value):
    text = str(value).strip().lower().replace('_', '-')
    if text in ('elastic', 'none'):
        return RESPONSE_ELASTIC
    if text in ('constant-q', 'constantq'):
        return RESPONSE_CONSTANT_Q
    if text in ('frequency-q', 'frequencyq', 'frequency-dependent-q'):
        return RESPONSE_FREQUENCY_Q
    return text


def q_storage_code(storage):
    return Q_STORAGE_COARSE_GRAINED if storage == 'coarse_grained' else Q_STORAGE_CONVENTIONAL


def memory_components_for_mode(mode):
    return 3 if str(mode).upper() == 'II' else 2


def q_memory_shape(p, side=None):
    ncomp = memory_components_for_mode(p['mode'])
    n_mech_storage = 1 if p['q_storage'] == 'coarse_grained' else int(p['q_mechanisms'])
    if side == 'left':
        nx = int(p['nx_left'])
    elif side == 'right':
        nx = int(p['nx_right'])
    else:
        nx = int(p['nx'])
    return (nx, int(p['ny']), n_mech_storage, ncomp)


def q_memory_mib(p):
    if p['response'] == RESPONSE_ELASTIC:
        return 0.0
    n_values = np.prod(q_memory_shape(p, 'left')) + np.prod(q_memory_shape(p, 'right'))
    return float(n_values * np.dtype(np.float64).itemsize / (1024.0 ** 2))


def build_coarse_mechanism_ids(p):
    """Return left/right mechanism-id maps for coarse-grained Q storage."""
    nx_l = int(p['nx_left'])
    nx_r = int(p['nx_right'])
    ny = int(p['ny'])
    n_mech = int(p['q_mechanisms'])
    ids_l = np.zeros((nx_l, ny), dtype=np.int64)
    ids_r = np.zeros((nx_r, ny), dtype=np.int64)
    if p['q_storage'] != 'coarse_grained':
        return ids_l, ids_r

    pattern = p['coarse_grain_pattern']
    seed = int(p['coarse_grain_seed'])
    if pattern == 'random':
        rng_l = np.random.default_rng(seed)
        rng_r = np.random.default_rng(seed + 1)
        ids_l[:, :] = rng_l.integers(0, n_mech, size=(nx_l, ny))
        ids_r[:, :] = rng_r.integers(0, n_mech, size=(nx_r, ny))
    else:
        tile_x = max(1, int(p['coarse_grain_tile_x']))
        tile_y = max(1, int(p['coarse_grain_tile_y']))
        for i in range(nx_l):
            for j in range(ny):
                ids_l[i, j] = ((i // tile_x) + (j // tile_y)) % n_mech
        for i in range(nx_r):
            for j in range(ny):
                ids_r[i, j] = ((i // tile_x) + (j // tile_y) + 1) % n_mech
    return ids_l, ids_r


def _relaxation_times(n_mech, fmin, fmax):
    freqs = np.geomspace(float(fmin), float(fmax), int(n_mech))
    return 1.0 / (2.0 * np.pi * freqs)


def _constant_weights(n_mech, q_value):
    q = max(float(q_value), 1.0)
    # Conservative small-strain memory strength. This is intentionally modest:
    # it provides damping without risking negative effective moduli in the
    # first implementation slice.
    total = min(0.5, 1.0 / q)
    return np.full(int(n_mech), total / int(n_mech), dtype=np.float64)


def _frequency_weights(n_mech, q0, gamma):
    base = _constant_weights(n_mech, q0)
    if int(n_mech) == 1:
        return base
    scale = np.linspace(0.75, 1.25, int(n_mech)) ** max(0.0, float(gamma))
    weights = base * scale
    total = np.sum(weights)
    if total > 0.5:
        weights *= 0.5 / total
    return weights.astype(np.float64)


def builtin_coefficients(p):
    n_mech = int(p['q_mechanisms'])
    tau = _relaxation_times(n_mech, p['q_fit_fmin'], p['q_fit_fmax'])
    if p['response'] == RESPONSE_CONSTANT_Q:
        weight_p = _constant_weights(n_mech, p['Qp'])
        weight_s = _constant_weights(n_mech, p['Qs'])
    else:
        tau = tau / max(float(p['q_transition_frequency']), 1.0e-12)
        weight_p = _frequency_weights(n_mech, p['Qp0'], p['q_gamma_p'])
        weight_s = _frequency_weights(n_mech, p['Qs0'], p['q_gamma_s'])
    return tau.copy(), weight_p, tau.copy(), weight_s


def file_coefficients(path):
    with open(path) as f:
        data = json.load(f)
    return (
        np.asarray(data['tau_p'], dtype=np.float64),
        np.asarray(data['weight_p'], dtype=np.float64),
        np.asarray(data['tau_s'], dtype=np.float64),
        np.asarray(data['weight_s'], dtype=np.float64),
    )


def _nnls_q_weights(A, target):
    """Solve for nonnegative Q weights via NNLS and cap their sum below 1."""
    from scipy.optimize import nnls  # noqa: PLC0415
    weights, _ = nnls(A, target)
    total = np.sum(weights)
    if total >= 0.95:
        weights *= 0.95 / total
    return weights


def solve_coefficients(p):
    """Fit Q relaxation weights by NNLS over the configured frequency band.

    Fixes relaxation times geometrically spaced over [q_fit_fmin, q_fit_fmax]
    and solves for nonnegative weights minimising the L2 norm of the SLS
    Q^{-1} residual sampled at n_freqs points.  Requires scipy (optional
    dependency installable via ``pip install waveqlab2d[fit]``).
    """
    try:
        import scipy.optimize  # noqa: F401, PLC0415
    except ImportError as exc:
        raise ImportError(
            "q_coeff_source='solve' requires scipy. "
            "Install it with: pip install waveqlab2d[fit]"
        ) from exc

    n_mech = int(p['q_mechanisms'])
    fmin = float(p['q_fit_fmin'])
    fmax = float(p['q_fit_fmax'])
    n_freqs = max(100, 20 * n_mech)

    freqs = np.geomspace(fmin, fmax, n_freqs)
    omega = 2.0 * np.pi * freqs

    tau = _relaxation_times(n_mech, fmin, fmax)
    if p['response'] == RESPONSE_FREQUENCY_Q:
        fT = max(float(p['q_transition_frequency']), 1.0e-12)
        tau = tau / fT

    # SLS basis: Q^{-1}(f) = 2 * sum_m w_m * (omega*tau_m) / (1 + (omega*tau_m)^2)
    om_tau = np.outer(omega, tau)
    A = 2.0 * om_tau / (1.0 + om_tau ** 2)

    if p['response'] == RESPONSE_CONSTANT_Q:
        target_p = np.full(n_freqs, 1.0 / max(float(p['Qp']), 1.0))
        target_s = np.full(n_freqs, 1.0 / max(float(p['Qs']), 1.0))
    else:
        qp0 = max(float(p['Qp0']), 1.0)
        qs0 = max(float(p['Qs0']), 1.0)
        gamma_p = max(0.0, float(p['q_gamma_p']))
        gamma_s = max(0.0, float(p['q_gamma_s']))
        fT = max(float(p['q_transition_frequency']), 1.0e-12)
        target_p = np.where(
            freqs <= fT, 1.0 / qp0, (1.0 / qp0) * (fT / freqs) ** gamma_p)
        target_s = np.where(
            freqs <= fT, 1.0 / qs0, (1.0 / qs0) * (fT / freqs) ** gamma_s)

    weight_p = _nnls_q_weights(A, target_p)
    weight_s = _nnls_q_weights(A, target_s)

    return tau.copy(), weight_p, tau.copy(), weight_s


def validate_coefficients(tau_p, weight_p, tau_s, weight_s, n_mech):
    arrays = (tau_p, weight_p, tau_s, weight_s)
    for arr in arrays:
        if arr.shape != (int(n_mech),):
            raise ValueError(f"Q coefficient shape {arr.shape} does not match q_mechanisms={n_mech}")
        if not np.isfinite(arr).all():
            raise ValueError("Q coefficients must be finite")
    if np.any(tau_p <= 0.0) or np.any(tau_s <= 0.0):
        raise ValueError("Q relaxation times must be positive")
    if np.any(weight_p < 0.0) or np.any(weight_s < 0.0):
        raise ValueError("Q weights must be nonnegative")
    if np.sum(weight_p) >= 1.0 or np.sum(weight_s) >= 1.0:
        raise ValueError("Q total weights must be less than 1")


def build_q_model(p):
    response = p['response']
    n_mech = int(p['q_mechanisms'])
    if response == RESPONSE_ELASTIC:
        empty = np.zeros(0, dtype=np.float64)
        return QModel(False, response, p['q_storage'], q_storage_code(p['q_storage']),
                      0, empty, empty, empty, empty, 0.0, 0.0)

    if p['q_coeff_source'] == 'file':
        tau_p, weight_p, tau_s, weight_s = file_coefficients(p['q_coeff_file'])
    elif p['q_coeff_source'] == 'solve':
        tau_p, weight_p, tau_s, weight_s = solve_coefficients(p)
    else:
        tau_p, weight_p, tau_s, weight_s = builtin_coefficients(p)

    validate_coefficients(tau_p, weight_p, tau_s, weight_s, n_mech)
    conventional_values = (
        (int(p['nx_left']) + int(p['nx_right']))
        * int(p['ny'])
        * n_mech
        * memory_components_for_mode(p['mode'])
    )
    stored_values = np.prod(q_memory_shape(p, 'left')) + np.prod(q_memory_shape(p, 'right'))
    ratio = float(stored_values / conventional_values) if conventional_values else 0.0
    return QModel(
        True,
        response,
        p['q_storage'],
        q_storage_code(p['q_storage']),
        n_mech,
        np.ascontiguousarray(tau_p, dtype=np.float64),
        np.ascontiguousarray(weight_p, dtype=np.float64),
        np.ascontiguousarray(tau_s, dtype=np.float64),
        np.ascontiguousarray(weight_s, dtype=np.float64),
        q_memory_mib(p),
        ratio,
    )


def validate_q_params(p):
    errors = []
    if p['response'] not in VALID_RESPONSES:
        errors.append(f"response='{p['response']}' must be one of {VALID_RESPONSES}")
    if p['q_storage'] not in VALID_Q_STORAGE:
        errors.append(f"q_storage='{p['q_storage']}' must be one of {VALID_Q_STORAGE}")
    if int(p['q_mechanisms']) not in VALID_Q_MECHANISMS:
        errors.append(f"q_mechanisms={p['q_mechanisms']} must be one of {VALID_Q_MECHANISMS}")
    if p['q_coeff_source'] not in VALID_Q_COEFF_SOURCES:
        errors.append(
            f"q_coeff_source='{p['q_coeff_source']}' must be one of {VALID_Q_COEFF_SOURCES}")
    if p['q_fit_method'] not in VALID_Q_FIT_METHODS:
        errors.append(f"q_fit_method='{p['q_fit_method']}' must be one of {VALID_Q_FIT_METHODS}")
    if p['q_coeff_source'] == 'file' and not os.path.isfile(p['q_coeff_file']):
        errors.append(f"q_coeff_source=file requires existing q_coeff_file='{p['q_coeff_file']}'")
    if p['coarse_grain'] != (p['q_storage'] == 'coarse_grained'):
        errors.append("coarse_grain=true requires q_storage=coarse_grained and vice versa")
    if p['coarse_grain_tile_x'] < 1 or p['coarse_grain_tile_y'] < 1:
        errors.append("coarse_grain_tile_x and coarse_grain_tile_y must be >= 1")
    if p['coarse_grain_pattern'] not in ('cyclic', 'random'):
        errors.append("coarse_grain_pattern must be one of ('cyclic', 'random')")
    if p['q_fit_fmin'] <= 0.0 or p['q_fit_fmax'] <= p['q_fit_fmin']:
        errors.append("q_fit_fmin must be positive and q_fit_fmax must be larger")
    if p['q_min'] <= 0.0:
        errors.append("q_min must be positive")
    if p['response'] == RESPONSE_CONSTANT_Q:
        if p['Qp'] < p['q_min'] or p['Qs'] < p['q_min']:
            errors.append("Qp and Qs must be >= q_min for constant-Q")
    if p['response'] == RESPONSE_FREQUENCY_Q:
        if p['Qp0'] < p['q_min'] or p['Qs0'] < p['q_min']:
            errors.append("Qp0 and Qs0 must be >= q_min for frequency-Q")
        if p['q_transition_frequency'] <= 0.0:
            errors.append("q_transition_frequency must be positive")
        if p['q_gamma_p'] < 0.0 or p['q_gamma_s'] < 0.0:
            errors.append("q_gamma_p and q_gamma_s must be nonnegative")
    return errors
