"""Runge-Kutta time-integration kernel."""

import numpy as np
from numba import njit

from .constants import FD_CENTRAL_CODE
from .rates import (
    elastic_rate_2d,
    elastic_rate_asym_2d,
    elastic_rate_ncf_2d,
    elastic_rate_paired_2d,
    elastic_rate_paired_asym_2d,
    elastic_rate_paired_pml_2d,
    elastic_rate_paired_pml_asym_2d,
    elastic_rate_paired_pml_q_asym_2d,
    elastic_rate_paired_q_asym_2d,
    elastic_rate_pml_2d,
    elastic_rate_pml_asym_2d,
    elastic_rate_pml_q_asym_2d,
    elastic_rate_q_asym_2d,
)


@njit(cache=True)
def _elastic_rate_q_dispatch(D_l, D_r, q_rate_l, q_rate_r,
                              F_l, F_r, q_l, q_r, q_id_l, q_id_r,
                              slip, psi, dslip, dpsi,
                              fault_output0,
                              friction_params, Y_arr, Y0, t,
                              nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                              fd_type_code, sbp_family_code,
                              r_l, r_r,
                              rho, twomulam, mu,
                              mode, fric_flag, nuc_flag,
                              rs_nucleation_radius,
                              rs_nucleation_stress,
                              rs_nucleation_rise_time,
                              source_type_flag,
                              x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                              tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code):
    if fd_type_code == FD_CENTRAL_CODE:
        elastic_rate_q_asym_2d(
            D_l, D_r, q_rate_l, q_rate_r,
            F_l, F_r, q_l, q_r, q_id_l, q_id_r,
            slip, psi, dslip, dpsi,
            fault_output0,
            friction_params, Y_arr, Y0, t,
            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
            fd_type_code, sbp_family_code,
            r_l, r_r,
            rho, twomulam, mu,
            mode, fric_flag, nuc_flag,
            rs_nucleation_radius,
            rs_nucleation_stress,
            rs_nucleation_rise_time,
            source_type_flag,
            x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)
    else:
        elastic_rate_paired_q_asym_2d(
            D_l, D_r, q_rate_l, q_rate_r,
            F_l, F_r, q_l, q_r, q_id_l, q_id_r,
            slip, psi, dslip, dpsi,
            fault_output0,
            friction_params, Y_arr, Y0, t,
            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
            fd_type_code, sbp_family_code,
            r_l, r_r,
            rho, twomulam, mu,
            mode, fric_flag, nuc_flag,
            rs_nucleation_radius,
            rs_nucleation_stress,
            rs_nucleation_rise_time,
            source_type_flag,
            x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)


@njit(cache=True)
def _elastic_rate_pml_q_dispatch(D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
                                  F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
                                  slip, psi, dslip, dpsi,
                                  fault_output0,
                                  friction_params, Y_arr, Y0, t,
                                  nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                                  fd_type_code, sbp_family_code,
                                  r_l, r_r,
                                  rho, twomulam, mu,
                                  mode, fric_flag, nuc_flag,
                                  rs_nucleation_radius,
                                  rs_nucleation_stress,
                                  rs_nucleation_rise_time,
                                  source_type_flag,
                                  x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                                  sigma_x_l, sigma_x_r, sigma_y,
                                  tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code):
    if fd_type_code == FD_CENTRAL_CODE:
        elastic_rate_pml_q_asym_2d(
            D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
            F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
            slip, psi, dslip, dpsi,
            fault_output0,
            friction_params, Y_arr, Y0, t,
            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
            fd_type_code, sbp_family_code,
            r_l, r_r,
            rho, twomulam, mu,
            mode, fric_flag, nuc_flag,
            rs_nucleation_radius,
            rs_nucleation_stress,
            rs_nucleation_rise_time,
            source_type_flag,
            x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            sigma_x_l, sigma_x_r, sigma_y,
            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)
    else:
        elastic_rate_paired_pml_q_asym_2d(
            D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
            F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
            slip, psi, dslip, dpsi,
            fault_output0,
            friction_params, Y_arr, Y0, t,
            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
            fd_type_code, sbp_family_code,
            r_l, r_r,
            rho, twomulam, mu,
            mode, fric_flag, nuc_flag,
            rs_nucleation_radius,
            rs_nucleation_stress,
            rs_nucleation_rise_time,
            source_type_flag,
            x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            sigma_x_l, sigma_x_r, sigma_y,
            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)


@njit(cache=True)
def rk4_step_2d(F_l, F_r, slip, psi,
                friction_params, Y_arr, Y0, t,
                nx, ny, nf, dx, dy, dt, order,
                fd_type_code, sbp_family_code,
                r_l, r_r,
                rho, twomulam, mu,
                mode, fric_flag, nuc_flag,
                rs_nucleation_radius,
                rs_nucleation_stress,
                rs_nucleation_rise_time,
                source_type_flag,
                x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                fault_output0):
    """
    Classical 4th-order Runge-Kutta step.
    Modifies F_l, F_r, slip, psi, fault_output0 in place.

    fault_output0: float64[ny, 6] — updated from stage-1 (k1) rates.

    Returns (dslip_k4, dpsi_k4): fault-point rates from final stage
    (can be used for convergence diagnostics).
    """
    # ── Stage 1 ──────────────────────────────────────────────────────────────
    k1_l    = np.empty_like(F_l)
    k1_r    = np.empty_like(F_r)
    k1_slip = np.empty(ny)
    k1_psi  = np.empty(ny)
    fo1     = np.empty((ny, 6))   # stage-1 fault output → write to fault_output0

    elastic_rate_2d(k1_l, k1_r, F_l, F_r,
                     slip, psi, k1_slip, k1_psi, fo1,
                     friction_params, Y_arr, Y0, t,
                     nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                     rho, twomulam, mu, mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    fault_output0[:, :] = fo1[:, :]   # record stage-1 data as "current" fault state

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    k2_l    = np.empty_like(F_l)
    k2_r    = np.empty_like(F_r)
    k2_slip = np.empty(ny)
    k2_psi  = np.empty(ny)
    fo2     = np.empty((ny, 6))

    elastic_rate_2d(k2_l, k2_r, F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
                     slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
                     k2_slip, k2_psi, fo2,
                     friction_params, Y_arr, Y0, t + 0.5 * dt,
                     nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                     rho, twomulam, mu, mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    # ── Stage 3 ──────────────────────────────────────────────────────────────
    k3_l    = np.empty_like(F_l)
    k3_r    = np.empty_like(F_r)
    k3_slip = np.empty(ny)
    k3_psi  = np.empty(ny)
    fo3     = np.empty((ny, 6))

    elastic_rate_2d(k3_l, k3_r, F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
                     slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
                     k3_slip, k3_psi, fo3,
                     friction_params, Y_arr, Y0, t + 0.5 * dt,
                     nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                     rho, twomulam, mu, mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    # ── Stage 4 ──────────────────────────────────────────────────────────────
    k4_l    = np.empty_like(F_l)
    k4_r    = np.empty_like(F_r)
    k4_slip = np.empty(ny)
    k4_psi  = np.empty(ny)
    fo4     = np.empty((ny, 6))

    elastic_rate_2d(k4_l, k4_r, F_l + dt * k3_l, F_r + dt * k3_r,
                     slip + dt * k3_slip, psi + dt * k3_psi,
                     k4_slip, k4_psi, fo4,
                     friction_params, Y_arr, Y0, t + dt,
                     nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                     rho, twomulam, mu, mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    # ── In-place state update ─────────────────────────────────────────────────
    c = dt / 6.0
    F_l   += c * (k1_l    + 2.0 * k2_l    + 2.0 * k3_l    + k4_l)
    F_r   += c * (k1_r    + 2.0 * k2_r    + 2.0 * k3_r    + k4_r)
    slip  += c * (k1_slip  + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi   += c * (k1_psi   + 2.0 * k2_psi  + 2.0 * k3_psi  + k4_psi)

    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_paired_2d(F_l, F_r, slip, psi,
                friction_params, Y_arr, Y0, t,
                nx, ny, nf, dx, dy, dt, order,
                fd_type_code, sbp_family_code,
                r_l, r_r,
                rho, twomulam, mu,
                mode, fric_flag, nuc_flag,
                rs_nucleation_radius,
                rs_nucleation_stress,
                rs_nucleation_rise_time,
                source_type_flag,
                x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                fault_output0):
    """
    Classical 4th-order Runge-Kutta step for paired upwind SBP rates.
    Modifies F_l, F_r, slip, psi, fault_output0 in place.

    fault_output0: float64[ny, 6] — updated from stage-1 (k1) rates.

    Returns (dslip_k4, dpsi_k4): fault-point rates from final stage
    (can be used for convergence diagnostics).
    """
    # ── Stage 1 ──────────────────────────────────────────────────────────────
    k1_l    = np.empty_like(F_l)
    k1_r    = np.empty_like(F_r)
    k1_slip = np.empty(ny)
    k1_psi  = np.empty(ny)
    fo1     = np.empty((ny, 6))   # stage-1 fault output → write to fault_output0

    elastic_rate_paired_2d(k1_l, k1_r, F_l, F_r,
                     slip, psi, k1_slip, k1_psi, fo1,
                     friction_params, Y_arr, Y0, t,
                     nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                     rho, twomulam, mu, mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    fault_output0[:, :] = fo1[:, :]   # record stage-1 data as "current" fault state

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    k2_l    = np.empty_like(F_l)
    k2_r    = np.empty_like(F_r)
    k2_slip = np.empty(ny)
    k2_psi  = np.empty(ny)
    fo2     = np.empty((ny, 6))

    elastic_rate_paired_2d(k2_l, k2_r, F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
                     slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
                     k2_slip, k2_psi, fo2,
                     friction_params, Y_arr, Y0, t + 0.5 * dt,
                     nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                     rho, twomulam, mu, mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    # ── Stage 3 ──────────────────────────────────────────────────────────────
    k3_l    = np.empty_like(F_l)
    k3_r    = np.empty_like(F_r)
    k3_slip = np.empty(ny)
    k3_psi  = np.empty(ny)
    fo3     = np.empty((ny, 6))

    elastic_rate_paired_2d(k3_l, k3_r, F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
                     slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
                     k3_slip, k3_psi, fo3,
                     friction_params, Y_arr, Y0, t + 0.5 * dt,
                     nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                     rho, twomulam, mu, mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    # ── Stage 4 ──────────────────────────────────────────────────────────────
    k4_l    = np.empty_like(F_l)
    k4_r    = np.empty_like(F_r)
    k4_slip = np.empty(ny)
    k4_psi  = np.empty(ny)
    fo4     = np.empty((ny, 6))

    elastic_rate_paired_2d(k4_l, k4_r, F_l + dt * k3_l, F_r + dt * k3_r,
                     slip + dt * k3_slip, psi + dt * k3_psi,
                     k4_slip, k4_psi, fo4,
                     friction_params, Y_arr, Y0, t + dt,
                     nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                     rho, twomulam, mu, mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    # ── In-place state update ─────────────────────────────────────────────────
    c = dt / 6.0
    F_l   += c * (k1_l    + 2.0 * k2_l    + 2.0 * k3_l    + k4_l)
    F_r   += c * (k1_r    + 2.0 * k2_r    + 2.0 * k3_r    + k4_r)
    slip  += c * (k1_slip  + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi   += c * (k1_psi   + 2.0 * k2_psi  + 2.0 * k3_psi  + k4_psi)

    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_pml_2d(F_l, F_r, aux_l, aux_r, slip, psi,
                    friction_params, Y_arr, Y0, t,
                    nx, ny, nf, dx, dy, dt, order,
                    fd_type_code, sbp_family_code,
                    r_l, r_r,
                    rho, twomulam, mu,
                    mode, fric_flag, nuc_flag,
                    rs_nucleation_radius,
                    rs_nucleation_stress,
                    rs_nucleation_rise_time,
                    source_type_flag,
                    x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                    sigma_x_l, sigma_x_r, sigma_y,
                    fault_output0):
    """Classical RK4 step for central SBP plus unsplit PML auxiliaries."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_aux_l = np.empty_like(aux_l)
    k1_aux_r = np.empty_like(aux_r)
    k1_slip = np.empty(ny)
    k1_psi = np.empty(ny)
    fo1 = np.empty((ny, 6))

    elastic_rate_pml_2d(k1_l, k1_r, k1_aux_l, k1_aux_r, F_l, F_r, aux_l, aux_r,
                         slip, psi, k1_slip, k1_psi, fo1,
                         friction_params, Y_arr, Y0, t,
                         nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
                         rho, twomulam, mu, mode, fric_flag, nuc_flag,
                         rs_nucleation_radius, rs_nucleation_stress,
                         rs_nucleation_rise_time, source_type_flag,
                         x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                         sigma_x_l, sigma_x_r, sigma_y)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_aux_l = np.empty_like(aux_l)
    k2_aux_r = np.empty_like(aux_r)
    k2_slip = np.empty(ny)
    k2_psi = np.empty(ny)
    fo2 = np.empty((ny, 6))

    elastic_rate_pml_2d(
        k2_l, k2_r, k2_aux_l, k2_aux_r,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        aux_l + 0.5 * dt * k1_aux_l, aux_r + 0.5 * dt * k1_aux_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        k2_slip, k2_psi, fo2,
        friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_aux_l = np.empty_like(aux_l)
    k3_aux_r = np.empty_like(aux_r)
    k3_slip = np.empty(ny)
    k3_psi = np.empty(ny)
    fo3 = np.empty((ny, 6))

    elastic_rate_pml_2d(
        k3_l, k3_r, k3_aux_l, k3_aux_r,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        aux_l + 0.5 * dt * k2_aux_l, aux_r + 0.5 * dt * k2_aux_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        k3_slip, k3_psi, fo3,
        friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_aux_l = np.empty_like(aux_l)
    k4_aux_r = np.empty_like(aux_r)
    k4_slip = np.empty(ny)
    k4_psi = np.empty(ny)
    fo4 = np.empty((ny, 6))

    elastic_rate_pml_2d(
        k4_l, k4_r, k4_aux_l, k4_aux_r,
        F_l + dt * k3_l, F_r + dt * k3_r,
        aux_l + dt * k3_aux_l, aux_r + dt * k3_aux_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        k4_slip, k4_psi, fo4,
        friction_params, Y_arr, Y0, t + dt,
        nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    aux_l += c * (k1_aux_l + 2.0 * k2_aux_l + 2.0 * k3_aux_l + k4_aux_l)
    aux_r += c * (k1_aux_r + 2.0 * k2_aux_r + 2.0 * k3_aux_r + k4_aux_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)

    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_paired_pml_2d(F_l, F_r, aux_l, aux_r, slip, psi,
                           friction_params, Y_arr, Y0, t,
                           nx, ny, nf, dx, dy, dt, order,
                           fd_type_code, sbp_family_code,
                           r_l, r_r,
                           rho, twomulam, mu,
                           mode, fric_flag, nuc_flag,
                           rs_nucleation_radius,
                           rs_nucleation_stress,
                           rs_nucleation_rise_time,
                           source_type_flag,
                           x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                           sigma_x_l, sigma_x_r, sigma_y,
                           fault_output0):
    """Classical RK4 step for paired upwind/DRP SBP plus unsplit PML auxiliaries."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_aux_l = np.empty_like(aux_l)
    k1_aux_r = np.empty_like(aux_r)
    k1_slip = np.empty(ny)
    k1_psi = np.empty(ny)
    fo1 = np.empty((ny, 6))

    elastic_rate_paired_pml_2d(
        k1_l, k1_r, k1_aux_l, k1_aux_r, F_l, F_r, aux_l, aux_r,
        slip, psi, k1_slip, k1_psi, fo1,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_aux_l = np.empty_like(aux_l)
    k2_aux_r = np.empty_like(aux_r)
    k2_slip = np.empty(ny)
    k2_psi = np.empty(ny)
    fo2 = np.empty((ny, 6))

    elastic_rate_paired_pml_2d(
        k2_l, k2_r, k2_aux_l, k2_aux_r,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        aux_l + 0.5 * dt * k1_aux_l, aux_r + 0.5 * dt * k1_aux_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        k2_slip, k2_psi, fo2,
        friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_aux_l = np.empty_like(aux_l)
    k3_aux_r = np.empty_like(aux_r)
    k3_slip = np.empty(ny)
    k3_psi = np.empty(ny)
    fo3 = np.empty((ny, 6))

    elastic_rate_paired_pml_2d(
        k3_l, k3_r, k3_aux_l, k3_aux_r,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        aux_l + 0.5 * dt * k2_aux_l, aux_r + 0.5 * dt * k2_aux_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        k3_slip, k3_psi, fo3,
        friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_aux_l = np.empty_like(aux_l)
    k4_aux_r = np.empty_like(aux_r)
    k4_slip = np.empty(ny)
    k4_psi = np.empty(ny)
    fo4 = np.empty((ny, 6))

    elastic_rate_paired_pml_2d(
        k4_l, k4_r, k4_aux_l, k4_aux_r,
        F_l + dt * k3_l, F_r + dt * k3_r,
        aux_l + dt * k3_aux_l, aux_r + dt * k3_aux_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        k4_slip, k4_psi, fo4,
        friction_params, Y_arr, Y0, t + dt,
        nx, ny, nf, dx, dy, order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    aux_l += c * (k1_aux_l + 2.0 * k2_aux_l + 2.0 * k3_aux_l + k4_aux_l)
    aux_r += c * (k1_aux_r + 2.0 * k2_aux_r + 2.0 * k3_aux_r + k4_aux_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)

    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_asym_2d(F_l, F_r, slip, psi,
                     friction_params, Y_arr, Y0, t,
                     nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, order,
                     fd_type_code, sbp_family_code,
                     r_l, r_r,
                     rho, twomulam, mu,
                     mode, fric_flag, nuc_flag,
                     rs_nucleation_radius,
                     rs_nucleation_stress,
                     rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                     fault_output0):
    """RK4 step for central SBP with unequal left/right x grids."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_slip = np.empty(ny)
    k1_psi = np.empty(ny)
    fo1 = np.empty((ny, 6))

    elastic_rate_asym_2d(k1_l, k1_r, F_l, F_r,
                         slip, psi, k1_slip, k1_psi, fo1,
                         friction_params, Y_arr, Y0, t,
                         nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                         fd_type_code, sbp_family_code, r_l, r_r,
                         rho, twomulam, mu, mode, fric_flag, nuc_flag,
                         rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                         source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_slip = np.empty(ny)
    k2_psi = np.empty(ny)
    fo2 = np.empty((ny, 6))
    elastic_rate_asym_2d(k2_l, k2_r, F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
                         slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
                         k2_slip, k2_psi, fo2,
                         friction_params, Y_arr, Y0, t + 0.5 * dt,
                         nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                         fd_type_code, sbp_family_code, r_l, r_r,
                         rho, twomulam, mu, mode, fric_flag, nuc_flag,
                         rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                         source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_slip = np.empty(ny)
    k3_psi = np.empty(ny)
    fo3 = np.empty((ny, 6))
    elastic_rate_asym_2d(k3_l, k3_r, F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
                         slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
                         k3_slip, k3_psi, fo3,
                         friction_params, Y_arr, Y0, t + 0.5 * dt,
                         nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                         fd_type_code, sbp_family_code, r_l, r_r,
                         rho, twomulam, mu, mode, fric_flag, nuc_flag,
                         rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                         source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_slip = np.empty(ny)
    k4_psi = np.empty(ny)
    fo4 = np.empty((ny, 6))
    elastic_rate_asym_2d(k4_l, k4_r, F_l + dt * k3_l, F_r + dt * k3_r,
                         slip + dt * k3_slip, psi + dt * k3_psi,
                         k4_slip, k4_psi, fo4,
                         friction_params, Y_arr, Y0, t + dt,
                         nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                         fd_type_code, sbp_family_code, r_l, r_r,
                         rho, twomulam, mu, mode, fric_flag, nuc_flag,
                         rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                         source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_paired_asym_2d(F_l, F_r, slip, psi,
                            friction_params, Y_arr, Y0, t,
                            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, order,
                            fd_type_code, sbp_family_code,
                            r_l, r_r,
                            rho, twomulam, mu,
                            mode, fric_flag, nuc_flag,
                            rs_nucleation_radius,
                            rs_nucleation_stress,
                            rs_nucleation_rise_time,
                            source_type_flag,
                            x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                            fault_output0):
    """RK4 step for paired upwind/DRP SBP with unequal left/right x grids."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_slip = np.empty(ny)
    k1_psi = np.empty(ny)
    fo1 = np.empty((ny, 6))
    elastic_rate_paired_asym_2d(k1_l, k1_r, F_l, F_r,
                                slip, psi, k1_slip, k1_psi, fo1,
                                friction_params, Y_arr, Y0, t,
                                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                                fd_type_code, sbp_family_code, r_l, r_r,
                                rho, twomulam, mu, mode, fric_flag, nuc_flag,
                                rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                                source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_slip = np.empty(ny)
    k2_psi = np.empty(ny)
    fo2 = np.empty((ny, 6))
    elastic_rate_paired_asym_2d(k2_l, k2_r, F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
                                slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
                                k2_slip, k2_psi, fo2,
                                friction_params, Y_arr, Y0, t + 0.5 * dt,
                                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                                fd_type_code, sbp_family_code, r_l, r_r,
                                rho, twomulam, mu, mode, fric_flag, nuc_flag,
                                rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                                source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_slip = np.empty(ny)
    k3_psi = np.empty(ny)
    fo3 = np.empty((ny, 6))
    elastic_rate_paired_asym_2d(k3_l, k3_r, F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
                                slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
                                k3_slip, k3_psi, fo3,
                                friction_params, Y_arr, Y0, t + 0.5 * dt,
                                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                                fd_type_code, sbp_family_code, r_l, r_r,
                                rho, twomulam, mu, mode, fric_flag, nuc_flag,
                                rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                                source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_slip = np.empty(ny)
    k4_psi = np.empty(ny)
    fo4 = np.empty((ny, 6))
    elastic_rate_paired_asym_2d(k4_l, k4_r, F_l + dt * k3_l, F_r + dt * k3_r,
                                slip + dt * k3_slip, psi + dt * k3_psi,
                                k4_slip, k4_psi, fo4,
                                friction_params, Y_arr, Y0, t + dt,
                                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                                fd_type_code, sbp_family_code, r_l, r_r,
                                rho, twomulam, mu, mode, fric_flag, nuc_flag,
                                rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                                source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_pml_asym_2d(F_l, F_r, aux_l, aux_r, slip, psi,
                         friction_params, Y_arr, Y0, t,
                         nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, order,
                         fd_type_code, sbp_family_code,
                         r_l, r_r,
                         rho, twomulam, mu,
                         mode, fric_flag, nuc_flag,
                         rs_nucleation_radius,
                         rs_nucleation_stress,
                         rs_nucleation_rise_time,
                         source_type_flag,
                         x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                         sigma_x_l, sigma_x_r, sigma_y,
                         fault_output0):
    """RK4 step for central SBP plus PML with unequal left/right x grids."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_aux_l = np.empty_like(aux_l)
    k1_aux_r = np.empty_like(aux_r)
    k1_slip = np.empty(ny)
    k1_psi = np.empty(ny)
    fo1 = np.empty((ny, 6))
    elastic_rate_pml_asym_2d(k1_l, k1_r, k1_aux_l, k1_aux_r, F_l, F_r, aux_l, aux_r,
                             slip, psi, k1_slip, k1_psi, fo1,
                             friction_params, Y_arr, Y0, t,
                             nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                             fd_type_code, sbp_family_code, r_l, r_r,
                             rho, twomulam, mu, mode, fric_flag, nuc_flag,
                             rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
                             source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                             sigma_x_l, sigma_x_r, sigma_y)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_aux_l = np.empty_like(aux_l)
    k2_aux_r = np.empty_like(aux_r)
    k2_slip = np.empty(ny)
    k2_psi = np.empty(ny)
    fo2 = np.empty((ny, 6))
    elastic_rate_pml_asym_2d(
        k2_l, k2_r, k2_aux_l, k2_aux_r,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        aux_l + 0.5 * dt * k1_aux_l, aux_r + 0.5 * dt * k1_aux_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        k2_slip, k2_psi, fo2, friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_aux_l = np.empty_like(aux_l)
    k3_aux_r = np.empty_like(aux_r)
    k3_slip = np.empty(ny)
    k3_psi = np.empty(ny)
    fo3 = np.empty((ny, 6))
    elastic_rate_pml_asym_2d(
        k3_l, k3_r, k3_aux_l, k3_aux_r,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        aux_l + 0.5 * dt * k2_aux_l, aux_r + 0.5 * dt * k2_aux_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        k3_slip, k3_psi, fo3, friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_aux_l = np.empty_like(aux_l)
    k4_aux_r = np.empty_like(aux_r)
    k4_slip = np.empty(ny)
    k4_psi = np.empty(ny)
    fo4 = np.empty((ny, 6))
    elastic_rate_pml_asym_2d(
        k4_l, k4_r, k4_aux_l, k4_aux_r,
        F_l + dt * k3_l, F_r + dt * k3_r,
        aux_l + dt * k3_aux_l, aux_r + dt * k3_aux_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        k4_slip, k4_psi, fo4, friction_params, Y_arr, Y0, t + dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    aux_l += c * (k1_aux_l + 2.0 * k2_aux_l + 2.0 * k3_aux_l + k4_aux_l)
    aux_r += c * (k1_aux_r + 2.0 * k2_aux_r + 2.0 * k3_aux_r + k4_aux_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_paired_pml_asym_2d(F_l, F_r, aux_l, aux_r, slip, psi,
                                friction_params, Y_arr, Y0, t,
                                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, order,
                                fd_type_code, sbp_family_code,
                                r_l, r_r,
                                rho, twomulam, mu,
                                mode, fric_flag, nuc_flag,
                                rs_nucleation_radius,
                                rs_nucleation_stress,
                                rs_nucleation_rise_time,
                                source_type_flag,
                                x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                                sigma_x_l, sigma_x_r, sigma_y,
                                fault_output0):
    """RK4 step for paired upwind/DRP SBP plus PML with unequal x grids."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_aux_l = np.empty_like(aux_l)
    k1_aux_r = np.empty_like(aux_r)
    k1_slip = np.empty(ny)
    k1_psi = np.empty(ny)
    fo1 = np.empty((ny, 6))
    elastic_rate_paired_pml_asym_2d(
        k1_l, k1_r, k1_aux_l, k1_aux_r, F_l, F_r, aux_l, aux_r,
        slip, psi, k1_slip, k1_psi, fo1, friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_aux_l = np.empty_like(aux_l)
    k2_aux_r = np.empty_like(aux_r)
    k2_slip = np.empty(ny)
    k2_psi = np.empty(ny)
    fo2 = np.empty((ny, 6))
    elastic_rate_paired_pml_asym_2d(
        k2_l, k2_r, k2_aux_l, k2_aux_r,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        aux_l + 0.5 * dt * k1_aux_l, aux_r + 0.5 * dt * k1_aux_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        k2_slip, k2_psi, fo2, friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_aux_l = np.empty_like(aux_l)
    k3_aux_r = np.empty_like(aux_r)
    k3_slip = np.empty(ny)
    k3_psi = np.empty(ny)
    fo3 = np.empty((ny, 6))
    elastic_rate_paired_pml_asym_2d(
        k3_l, k3_r, k3_aux_l, k3_aux_r,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        aux_l + 0.5 * dt * k2_aux_l, aux_r + 0.5 * dt * k2_aux_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        k3_slip, k3_psi, fo3, friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_aux_l = np.empty_like(aux_l)
    k4_aux_r = np.empty_like(aux_r)
    k4_slip = np.empty(ny)
    k4_psi = np.empty(ny)
    fo4 = np.empty((ny, 6))
    elastic_rate_paired_pml_asym_2d(
        k4_l, k4_r, k4_aux_l, k4_aux_r,
        F_l + dt * k3_l, F_r + dt * k3_r,
        aux_l + dt * k3_aux_l, aux_r + dt * k3_aux_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        k4_slip, k4_psi, fo4, friction_params, Y_arr, Y0, t + dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    aux_l += c * (k1_aux_l + 2.0 * k2_aux_l + 2.0 * k3_aux_l + k4_aux_l)
    aux_r += c * (k1_aux_r + 2.0 * k2_aux_r + 2.0 * k3_aux_r + k4_aux_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_q_2d(F_l, F_r, q_l, q_r, q_id_l, q_id_r, slip, psi,
                  friction_params, Y_arr, Y0, t,
                  nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, order,
                  fd_type_code, sbp_family_code,
                  r_l, r_r,
                  rho, twomulam, mu,
                  mode, fric_flag, nuc_flag,
                  rs_nucleation_radius,
                  rs_nucleation_stress,
                  rs_nucleation_rise_time,
                  source_type_flag,
                  x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                  tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code,
                  fault_output0):
    """Classical RK4 step for central SBP plus Mode II Q memory."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_q_l = np.empty_like(q_l)
    k1_q_r = np.empty_like(q_r)
    k1_slip = np.empty(ny)
    k1_psi = np.empty(ny)
    fo1 = np.empty((ny, 6))

    _elastic_rate_q_dispatch(
        k1_l, k1_r, k1_q_l, k1_q_r, F_l, F_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, k1_slip, k1_psi, fo1, friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_q_l = np.empty_like(q_l)
    k2_q_r = np.empty_like(q_r)
    k2_slip = np.empty(ny)
    k2_psi = np.empty(ny)
    fo2 = np.empty((ny, 6))

    _elastic_rate_q_dispatch(
        k2_l, k2_r, k2_q_l, k2_q_r,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        q_l + 0.5 * dt * k1_q_l, q_r + 0.5 * dt * k1_q_r, q_id_l, q_id_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        k2_slip, k2_psi, fo2, friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_q_l = np.empty_like(q_l)
    k3_q_r = np.empty_like(q_r)
    k3_slip = np.empty(ny)
    k3_psi = np.empty(ny)
    fo3 = np.empty((ny, 6))

    _elastic_rate_q_dispatch(
        k3_l, k3_r, k3_q_l, k3_q_r,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        q_l + 0.5 * dt * k2_q_l, q_r + 0.5 * dt * k2_q_r, q_id_l, q_id_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        k3_slip, k3_psi, fo3, friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_q_l = np.empty_like(q_l)
    k4_q_r = np.empty_like(q_r)
    k4_slip = np.empty(ny)
    k4_psi = np.empty(ny)
    fo4 = np.empty((ny, 6))

    _elastic_rate_q_dispatch(
        k4_l, k4_r, k4_q_l, k4_q_r,
        F_l + dt * k3_l, F_r + dt * k3_r,
        q_l + dt * k3_q_l, q_r + dt * k3_q_r, q_id_l, q_id_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        k4_slip, k4_psi, fo4, friction_params, Y_arr, Y0, t + dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    q_l += c * (k1_q_l + 2.0 * k2_q_l + 2.0 * k3_q_l + k4_q_l)
    q_r += c * (k1_q_r + 2.0 * k2_q_r + 2.0 * k3_q_r + k4_q_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)

    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_pml_q_2d(F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r, slip, psi,
                      friction_params, Y_arr, Y0, t,
                      nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, order,
                      fd_type_code, sbp_family_code,
                      r_l, r_r,
                      rho, twomulam, mu,
                      mode, fric_flag, nuc_flag,
                      rs_nucleation_radius,
                      rs_nucleation_stress,
                      rs_nucleation_rise_time,
                      source_type_flag,
                      x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                      sigma_x_l, sigma_x_r, sigma_y,
                      tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code,
                      fault_output0):
    """Classical RK4 step for central SBP plus unsplit PML and Mode II Q."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_aux_l = np.empty_like(aux_l)
    k1_aux_r = np.empty_like(aux_r)
    k1_q_l = np.empty_like(q_l)
    k1_q_r = np.empty_like(q_r)
    k1_slip = np.empty(ny)
    k1_psi = np.empty(ny)
    fo1 = np.empty((ny, 6))

    _elastic_rate_pml_q_dispatch(
        k1_l, k1_r, k1_aux_l, k1_aux_r, k1_q_l, k1_q_r,
        F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, k1_slip, k1_psi, fo1, friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y, tau_p, weight_p, tau_s, weight_s,
        n_mech, q_storage_code)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_aux_l = np.empty_like(aux_l)
    k2_aux_r = np.empty_like(aux_r)
    k2_q_l = np.empty_like(q_l)
    k2_q_r = np.empty_like(q_r)
    k2_slip = np.empty(ny)
    k2_psi = np.empty(ny)
    fo2 = np.empty((ny, 6))

    _elastic_rate_pml_q_dispatch(
        k2_l, k2_r, k2_aux_l, k2_aux_r, k2_q_l, k2_q_r,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        aux_l + 0.5 * dt * k1_aux_l, aux_r + 0.5 * dt * k1_aux_r,
        q_l + 0.5 * dt * k1_q_l, q_r + 0.5 * dt * k1_q_r, q_id_l, q_id_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        k2_slip, k2_psi, fo2, friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y, tau_p, weight_p, tau_s, weight_s,
        n_mech, q_storage_code)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_aux_l = np.empty_like(aux_l)
    k3_aux_r = np.empty_like(aux_r)
    k3_q_l = np.empty_like(q_l)
    k3_q_r = np.empty_like(q_r)
    k3_slip = np.empty(ny)
    k3_psi = np.empty(ny)
    fo3 = np.empty((ny, 6))

    _elastic_rate_pml_q_dispatch(
        k3_l, k3_r, k3_aux_l, k3_aux_r, k3_q_l, k3_q_r,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        aux_l + 0.5 * dt * k2_aux_l, aux_r + 0.5 * dt * k2_aux_r,
        q_l + 0.5 * dt * k2_q_l, q_r + 0.5 * dt * k2_q_r, q_id_l, q_id_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        k3_slip, k3_psi, fo3, friction_params, Y_arr, Y0, t + 0.5 * dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y, tau_p, weight_p, tau_s, weight_s,
        n_mech, q_storage_code)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_aux_l = np.empty_like(aux_l)
    k4_aux_r = np.empty_like(aux_r)
    k4_q_l = np.empty_like(q_l)
    k4_q_r = np.empty_like(q_r)
    k4_slip = np.empty(ny)
    k4_psi = np.empty(ny)
    fo4 = np.empty((ny, 6))

    _elastic_rate_pml_q_dispatch(
        k4_l, k4_r, k4_aux_l, k4_aux_r, k4_q_l, k4_q_r,
        F_l + dt * k3_l, F_r + dt * k3_r,
        aux_l + dt * k3_aux_l, aux_r + dt * k3_aux_r,
        q_l + dt * k3_q_l, q_r + dt * k3_q_r, q_id_l, q_id_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        k4_slip, k4_psi, fo4, friction_params, Y_arr, Y0, t + dt,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y, tau_p, weight_p, tau_s, weight_s,
        n_mech, q_storage_code)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    aux_l += c * (k1_aux_l + 2.0 * k2_aux_l + 2.0 * k3_aux_l + k4_aux_l)
    aux_r += c * (k1_aux_r + 2.0 * k2_aux_r + 2.0 * k3_aux_r + k4_aux_r)
    q_l += c * (k1_q_l + 2.0 * k2_q_l + 2.0 * k3_q_l + k4_q_l)
    q_r += c * (k1_q_r + 2.0 * k2_q_r + 2.0 * k3_q_r + k4_q_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)

    return k4_slip, k4_psi


@njit(cache=True)
def rk4_step_ncf_2d(F_l, F_r, slip, psi,
                     friction_params, Y_arr, Y0, t,
                     P, R,
                     nx_l, nx_r, ny_l, ny_r, nf,
                     dx_l, dx_r, dy_l, dy_r, dt, order,
                     fd_type_code, sbp_family_code,
                     r_l, r_r,
                     rho, twomulam, mu,
                     mode, fric_flag, nuc_flag,
                     rs_nucleation_radius, rs_nucleation_stress,
                     rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                     fault_output0):
    """RK4 step for SAT central FD with nonconforming y grids.

    Left block has ny_l points (fine), right block has ny_r points (coarse).
    P[ny_l, ny_r] and R[ny_r, ny_l] are the SBP projection operators (left=fine).
    """
    ny_f = ny_l  # fine (fault) grid size

    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_slip = np.empty(ny_f)
    k1_psi = np.empty(ny_f)
    fo1 = np.empty((ny_f, 6))
    elastic_rate_ncf_2d(
        k1_l, k1_r, F_l, F_r,
        slip, psi, k1_slip, k1_psi, fo1,
        friction_params, Y_arr, Y0, t,
        P, R,
        nx_l, nx_r, ny_l, ny_r, nf, dx_l, dx_r, dy_l, dy_r, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    fault_output0[:, :] = fo1[:, :]

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_slip = np.empty(ny_f)
    k2_psi = np.empty(ny_f)
    fo2 = np.empty((ny_f, 6))
    elastic_rate_ncf_2d(
        k2_l, k2_r, F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        k2_slip, k2_psi, fo2,
        friction_params, Y_arr, Y0, t + 0.5 * dt,
        P, R,
        nx_l, nx_r, ny_l, ny_r, nf, dx_l, dx_r, dy_l, dy_r, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_slip = np.empty(ny_f)
    k3_psi = np.empty(ny_f)
    fo3 = np.empty((ny_f, 6))
    elastic_rate_ncf_2d(
        k3_l, k3_r, F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        k3_slip, k3_psi, fo3,
        friction_params, Y_arr, Y0, t + 0.5 * dt,
        P, R,
        nx_l, nx_r, ny_l, ny_r, nf, dx_l, dx_r, dy_l, dy_r, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_slip = np.empty(ny_f)
    k4_psi = np.empty(ny_f)
    fo4 = np.empty((ny_f, 6))
    elastic_rate_ncf_2d(
        k4_l, k4_r, F_l + dt * k3_l, F_r + dt * k3_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        k4_slip, k4_psi, fo4,
        friction_params, Y_arr, Y0, t + dt,
        P, R,
        nx_l, nx_r, ny_l, ny_r, nf, dx_l, dx_r, dy_l, dy_r, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
    return k4_slip, k4_psi
