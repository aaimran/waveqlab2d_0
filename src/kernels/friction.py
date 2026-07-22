"""Friction helper kernels."""

import math

from numba import njit


@njit(cache=True)
def _tau_strength_sw(slip_val, alp_s, alp_d, sigma_n, D_c, cohesion=0.0):
    """Fault strength for the slip-weakening law."""
    s_capped = slip_val if slip_val < D_c else D_c
    coeff = alp_s - (alp_s - alp_d) * s_capped / D_c
    return cohesion + coeff * sigma_n


@njit(cache=True)
def _rs_asinh_term(V, psi, V0, a):
    """Evaluate asinh((V / (2 V0)) * exp(psi / a)) without overflow."""
    if V <= 0.0:
        return 0.0

    log_arg = math.log(0.5 * V / V0) + psi / a
    if log_arg > 40.0:
        return math.log(V / V0) + psi / a
    if log_arg < -40.0:
        return math.exp(log_arg)
    return math.asinh(math.exp(log_arg))


@njit(cache=True)
def _regula_falsi(V, Phi, eta, sigma_n, psi, V0, a):
    """
    Solve the regularized rate-and-state friction equation.

    Uses the same Illinois-variant Regula-Falsi iteration as the legacy solver.
    """
    tol = 1.0e-12
    Vl = 0.0
    Vr = Phi / eta
    maxit = 5000

    coeff = a * sigma_n / eta
    rhs = Phi / eta

    fv = V + coeff * _rs_asinh_term(V, psi, V0, a) - rhs
    fl = Vl + coeff * _rs_asinh_term(Vl, psi, V0, a) - rhs
    fr = Vr + coeff * _rs_asinh_term(Vr, psi, V0, a) - rhs

    if math.fabs(fv) <= tol:
        return V
    if math.fabs(fl) <= tol:
        return Vl
    if math.fabs(fr) <= tol:
        return Vr

    err = 1.0
    k = 1
    while k <= maxit and err >= tol:
        V1 = V
        if fv * fl > tol:
            Vl = V
            V = Vr - (Vr - Vl) * fr / (fr - fl)
            fl = fv
        elif fv * fr > tol:
            Vr = V
            V = Vr - (Vr - Vl) * fr / (fr - fl)
            fr = fv
        fv = V + coeff * _rs_asinh_term(V, psi, V0, a) - rhs
        err = math.fabs(V - V1)
        k += 1
    return V
