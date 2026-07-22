"""Fault interface coupling kernel."""

import math

import numpy as np
from numba import njit, prange

from .constants import FRIC_NONE, FRIC_RS, FRIC_SW
from .friction import _regula_falsi, _tau_strength_sw


@njit(parallel=True, cache=True)
def _interface_kernel_2d(D_l, D_r, F_l, F_r,
                          slip, psi, dslip, dpsi,
                          friction_params, fault_output0,
                          nx, ny, nf, hx,
                          rho, twomulam, mu,
                          mode, t, Y_arr, Y0,
                          fric_flag, nuc_flag,
                          rs_nucleation_radius,
                          rs_nucleation_stress,
                          rs_nucleation_rise_time):
    """
    Fault interface coupling, friction, and state evolution.

    Applies SAT penalties to the shared fault boundary and writes the stage
    diagnostics in `fault_output0`.
    """
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu

    inv_hx = 1.0 / hx
    m = nx - 1

    for j in prange(ny):
        if mode == 2:
            vx_l = F_l[m, j, 0]
            vx_r = F_r[0, j, 0]
            vy_l = F_l[m, j, 1]
            vy_r = F_r[0, j, 1]
            Tx_l = F_l[m, j, 2]
            Tx_r = F_r[0, j, 2]
            Ty_l = F_l[m, j, 4]
            Ty_r = F_r[0, j, 4]
        else:
            vx_l = 0.0
            vx_r = 0.0
            vy_l = F_l[m, j, 0]
            vy_r = F_r[0, j, 0]
            Tx_l = 0.0
            Tx_r = 0.0
            Ty_l = F_l[m, j, 1]
            Ty_r = F_r[0, j, 1]

        if mode == 2:
            q_mx = zp * vx_l - Tx_l
            p_px = zp * vx_r + Tx_r
            eta_p = 0.5 * zp
            Phi_x = eta_p * (p_px / zp - q_mx / zp)
            vv_x = 0.0
            Tx_m = Phi_x
            Tx_p = Phi_x
            Vx_m = (p_px - Tx_p) / zp - vv_x
            Vx_p = (q_mx + Tx_m) / zp + vv_x
        else:
            Tx_m = 0.0
            Tx_p = 0.0
            Vx_m = 0.0
            Vx_p = 0.0

        raw_sigma = -(Tx_m + friction_params[8, j])
        sigma_n = raw_sigma if raw_sigma > 0.0 else 0.0

        q_sy = zs * vy_l - Ty_l
        p_py = zs * vy_r + Ty_r
        eta_s = 0.5 * zs
        Phi_y = 0.5 * (p_py - q_sy)

        tau = friction_params[2, j]
        if fric_flag == FRIC_RS:
            r_nuc = math.fabs(Y_arr[j] - Y0)
            F_nuc = 0.0
            if r_nuc < rs_nucleation_radius:
                r2 = r_nuc * r_nuc
                rad2 = rs_nucleation_radius * rs_nucleation_radius
                F_nuc = math.exp(r2 / (r2 - rad2))
            G_nuc = 0.0
            if t > 0.0 and t < rs_nucleation_rise_time:
                t_shift = t - rs_nucleation_rise_time
                G_nuc = math.exp(
                    t_shift * t_shift
                    / (t * (t - 2.0 * rs_nucleation_rise_time))
                )
            elif t >= rs_nucleation_rise_time:
                G_nuc = 1.0
            tau = tau + rs_nucleation_stress * F_nuc * G_nuc * nuc_flag

        if fric_flag < FRIC_SW:
            vv = 0.0
            Tau_h = Phi_y + tau
        elif fric_flag == FRIC_SW:
            alp_s = friction_params[9, j]
            alp_d = friction_params[10, j]
            D_c_j = friction_params[11, j]
            Tau_lock = Phi_y + tau
            T_str = _tau_strength_sw(
                slip[j], alp_s, alp_d, sigma_n, D_c_j,
                friction_params[12, j])
            if Tau_lock >= T_str:
                vv = (Tau_lock - T_str) / eta_s
                Tau_h = Tau_lock - eta_s * vv
            else:
                vv = 0.0
                Tau_h = Tau_lock
        else:
            V0_j = friction_params[7, j]
            a_j = friction_params[5, j]
            vv_init = math.fabs(vy_r - vy_l)
            if vv_init < 1.0e-16:
                vv_init = 1.0e-16
            vv = _regula_falsi(vv_init, Phi_y + tau, eta_s, sigma_n,
                               psi[j], V0_j, a_j)
            Tau_h = (Phi_y + tau) - eta_s * vv

        Ty_m = Tau_h - tau
        Ty_p = Tau_h - tau

        Vy_m = (p_py - Ty_p) / zs - vv
        Vy_p = (q_sy + Ty_m) / zs + vv

        if mode == 2:
            px_l = 0.5 * (zp * vx_l + Tx_l)
            Px_hat = 0.5 * (zp * Vx_m + Tx_m)
            dP_l = px_l - Px_hat
            D_l[m, j, 0] -= inv_hx * (1.0 / rho) * dP_l
            D_l[m, j, 2] -= inv_hx * (twomulam / zp) * dP_l
            D_l[m, j, 3] -= inv_hx * (lam / zp) * dP_l

            py_l = 0.5 * (zs * vy_l + Ty_l)
            Py_hat = 0.5 * (zs * Vy_m + Ty_m)
            dS_l = py_l - Py_hat
            D_l[m, j, 1] -= inv_hx * (1.0 / rho) * dS_l
            D_l[m, j, 4] -= inv_hx * (mu / zs) * dS_l
        else:
            py_l = 0.5 * (zs * vy_l + Ty_l)
            Py_hat = 0.5 * (zs * Vy_m + Ty_m)
            dS_l = py_l - Py_hat
            D_l[m, j, 0] -= inv_hx * (1.0 / rho) * dS_l
            D_l[m, j, 1] -= inv_hx * (mu / zs) * dS_l

        if mode == 2:
            qx_r = 0.5 * (zp * vx_r - Tx_r)
            Qx_hat = 0.5 * (zp * Vx_p - Tx_p)
            dP_r = qx_r - Qx_hat
            D_r[0, j, 0] -= inv_hx * (1.0 / rho) * dP_r
            D_r[0, j, 2] -= inv_hx * (-twomulam / zp) * dP_r
            D_r[0, j, 3] -= inv_hx * (-lam / zp) * dP_r

            qy_r = 0.5 * (zs * vy_r - Ty_r)
            Qy_hat = 0.5 * (zs * Vy_p - Ty_p)
            dS_r = qy_r - Qy_hat
            D_r[0, j, 1] -= inv_hx * (1.0 / rho) * dS_r
            D_r[0, j, 4] -= inv_hx * (-mu / zs) * dS_r
        else:
            qy_r = 0.5 * (zs * vy_r - Ty_r)
            Qy_hat = 0.5 * (zs * Vy_p - Ty_p)
            dS_r = qy_r - Qy_hat
            D_r[0, j, 0] -= inv_hx * (1.0 / rho) * dS_r
            D_r[0, j, 1] -= inv_hx * (-mu / zs) * dS_r

        vv_abs = math.fabs(Vy_p - Vy_m)
        if fric_flag <= FRIC_NONE:
            dslip[j] = 0.0
            dpsi[j] = 0.0
        else:
            dslip[j] = vv_abs
            b_j = friction_params[6, j]
            V0_j = friction_params[7, j]
            L0_j = friction_params[3, j]
            f0_j = friction_params[4, j]
            dpsi[j] = (
                b_j * V0_j / L0_j * math.exp(-(psi[j] - f0_j) / b_j)
                - vv_abs * b_j / L0_j
            )

        fault_output0[j, 0] = math.fabs(Vx_p - Vx_m)
        fault_output0[j, 1] = vv_abs
        fault_output0[j, 2] = Tx_m + friction_params[8, j]
        fault_output0[j, 3] = Ty_m + tau


@njit(parallel=True, cache=True)
def _interface_kernel_asym_2d(D_l, D_r, F_l, F_r,
                               slip, psi, dslip, dpsi,
                               friction_params, fault_output0,
                               nx_l, ny, nf, hx_l, hx_r,
                               rho, twomulam, mu,
                               mode, t, Y_arr, Y0,
                               fric_flag, nuc_flag,
                               rs_nucleation_radius,
                               rs_nucleation_stress,
                               rs_nucleation_rise_time):
    """Fault/interface coupling with separate left/right SBP boundary weights."""
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu

    inv_hx_l = 1.0 / hx_l
    inv_hx_r = 1.0 / hx_r
    m = nx_l - 1

    for j in prange(ny):
        if mode == 2:
            vx_l = F_l[m, j, 0]
            vx_r = F_r[0, j, 0]
            vy_l = F_l[m, j, 1]
            vy_r = F_r[0, j, 1]
            Tx_l = F_l[m, j, 2]
            Tx_r = F_r[0, j, 2]
            Ty_l = F_l[m, j, 4]
            Ty_r = F_r[0, j, 4]
        else:
            vx_l = 0.0
            vx_r = 0.0
            vy_l = F_l[m, j, 0]
            vy_r = F_r[0, j, 0]
            Tx_l = 0.0
            Tx_r = 0.0
            Ty_l = F_l[m, j, 1]
            Ty_r = F_r[0, j, 1]

        if mode == 2:
            q_mx = zp * vx_l - Tx_l
            p_px = zp * vx_r + Tx_r
            eta_p = 0.5 * zp
            Phi_x = eta_p * (p_px / zp - q_mx / zp)
            vv_x = 0.0
            Tx_m = Phi_x
            Tx_p = Phi_x
            Vx_m = (p_px - Tx_p) / zp - vv_x
            Vx_p = (q_mx + Tx_m) / zp + vv_x
        else:
            Tx_m = 0.0
            Tx_p = 0.0
            Vx_m = 0.0
            Vx_p = 0.0

        raw_sigma = -(Tx_m + friction_params[8, j])
        sigma_n = raw_sigma if raw_sigma > 0.0 else 0.0

        q_sy = zs * vy_l - Ty_l
        p_py = zs * vy_r + Ty_r
        eta_s = 0.5 * zs
        Phi_y = 0.5 * (p_py - q_sy)

        tau = friction_params[2, j]
        if fric_flag == FRIC_RS:
            r_nuc = math.fabs(Y_arr[j] - Y0)
            F_nuc = 0.0
            if r_nuc < rs_nucleation_radius:
                r2 = r_nuc * r_nuc
                rad2 = rs_nucleation_radius * rs_nucleation_radius
                F_nuc = math.exp(r2 / (r2 - rad2))
            G_nuc = 0.0
            if t > 0.0 and t < rs_nucleation_rise_time:
                t_shift = t - rs_nucleation_rise_time
                G_nuc = math.exp(
                    t_shift * t_shift
                    / (t * (t - 2.0 * rs_nucleation_rise_time))
                )
            elif t >= rs_nucleation_rise_time:
                G_nuc = 1.0
            tau = tau + rs_nucleation_stress * F_nuc * G_nuc * nuc_flag

        if fric_flag < FRIC_SW:
            vv = 0.0
            Tau_h = Phi_y + tau
        elif fric_flag == FRIC_SW:
            alp_s = friction_params[9, j]
            alp_d = friction_params[10, j]
            D_c_j = friction_params[11, j]
            Tau_lock = Phi_y + tau
            T_str = _tau_strength_sw(
                slip[j], alp_s, alp_d, sigma_n, D_c_j,
                friction_params[12, j])
            if Tau_lock >= T_str:
                vv = (Tau_lock - T_str) / eta_s
                Tau_h = Tau_lock - eta_s * vv
            else:
                vv = 0.0
                Tau_h = Tau_lock
        else:
            V0_j = friction_params[7, j]
            a_j = friction_params[5, j]
            vv_init = math.fabs(vy_r - vy_l)
            if vv_init < 1.0e-16:
                vv_init = 1.0e-16
            vv = _regula_falsi(vv_init, Phi_y + tau, eta_s, sigma_n,
                               psi[j], V0_j, a_j)
            Tau_h = (Phi_y + tau) - eta_s * vv

        Ty_m = Tau_h - tau
        Ty_p = Tau_h - tau

        Vy_m = (p_py - Ty_p) / zs - vv
        Vy_p = (q_sy + Ty_m) / zs + vv

        if mode == 2:
            px_l = 0.5 * (zp * vx_l + Tx_l)
            Px_hat = 0.5 * (zp * Vx_m + Tx_m)
            dP_l = px_l - Px_hat
            D_l[m, j, 0] -= inv_hx_l * (1.0 / rho) * dP_l
            D_l[m, j, 2] -= inv_hx_l * (twomulam / zp) * dP_l
            D_l[m, j, 3] -= inv_hx_l * (lam / zp) * dP_l

            py_l = 0.5 * (zs * vy_l + Ty_l)
            Py_hat = 0.5 * (zs * Vy_m + Ty_m)
            dS_l = py_l - Py_hat
            D_l[m, j, 1] -= inv_hx_l * (1.0 / rho) * dS_l
            D_l[m, j, 4] -= inv_hx_l * (mu / zs) * dS_l
        else:
            py_l = 0.5 * (zs * vy_l + Ty_l)
            Py_hat = 0.5 * (zs * Vy_m + Ty_m)
            dS_l = py_l - Py_hat
            D_l[m, j, 0] -= inv_hx_l * (1.0 / rho) * dS_l
            D_l[m, j, 1] -= inv_hx_l * (mu / zs) * dS_l

        if mode == 2:
            qx_r = 0.5 * (zp * vx_r - Tx_r)
            Qx_hat = 0.5 * (zp * Vx_p - Tx_p)
            dP_r = qx_r - Qx_hat
            D_r[0, j, 0] -= inv_hx_r * (1.0 / rho) * dP_r
            D_r[0, j, 2] -= inv_hx_r * (-twomulam / zp) * dP_r
            D_r[0, j, 3] -= inv_hx_r * (-lam / zp) * dP_r

            qy_r = 0.5 * (zs * vy_r - Ty_r)
            Qy_hat = 0.5 * (zs * Vy_p - Ty_p)
            dS_r = qy_r - Qy_hat
            D_r[0, j, 1] -= inv_hx_r * (1.0 / rho) * dS_r
            D_r[0, j, 4] -= inv_hx_r * (-mu / zs) * dS_r
        else:
            qy_r = 0.5 * (zs * vy_r - Ty_r)
            Qy_hat = 0.5 * (zs * Vy_p - Ty_p)
            dS_r = qy_r - Qy_hat
            D_r[0, j, 0] -= inv_hx_r * (1.0 / rho) * dS_r
            D_r[0, j, 1] -= inv_hx_r * (-mu / zs) * dS_r

        vv_abs = math.fabs(Vy_p - Vy_m)
        if fric_flag <= FRIC_NONE:
            dslip[j] = 0.0
            dpsi[j] = 0.0
        else:
            dslip[j] = vv_abs
            b_j = friction_params[6, j]
            V0_j = friction_params[7, j]
            L0_j = friction_params[3, j]
            f0_j = friction_params[4, j]
            dpsi[j] = (
                b_j * V0_j / L0_j * math.exp(-(psi[j] - f0_j) / b_j)
                - vv_abs * b_j / L0_j
            )

        fault_output0[j, 0] = math.fabs(Vx_p - Vx_m)
        fault_output0[j, 1] = vv_abs
        fault_output0[j, 2] = Tx_m + friction_params[8, j]
        fault_output0[j, 3] = Ty_m + tau


@njit(cache=True)
def _interface_kernel_ncf_fine_2d(D_l, F_l, F_r,
                                   pen_r,
                                   slip, psi, dslip, dpsi,
                                   friction_params, fault_output0,
                                   P, nx_l, ny_f, ny_c, nf, hx_l,
                                   rho, twomulam, mu,
                                   mode, t, Y_arr, Y0,
                                   fric_flag, nuc_flag,
                                   rs_nucleation_radius,
                                   rs_nucleation_stress,
                                   rs_nucleation_rise_time):
    """Fine-side pass of the nonconforming interface (left = fine block).

    Fills D_l and pen_r[ny_f, nf] (the coarse-side penalty on the fine grid).
    """
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    inv_hx_l = 1.0 / hx_l
    m = nx_l - 1

    for j_f in range(ny_f):
        if mode == 2:
            vx_r = 0.0
            vy_r = 0.0
            Tx_r = 0.0
            Ty_r = 0.0
            for k_c in range(ny_c):
                w = P[j_f, k_c]
                vx_r += w * F_r[0, k_c, 0]
                vy_r += w * F_r[0, k_c, 1]
                Tx_r += w * F_r[0, k_c, 2]
                Ty_r += w * F_r[0, k_c, 4]
            vx_l = F_l[m, j_f, 0]
            vy_l = F_l[m, j_f, 1]
            Tx_l = F_l[m, j_f, 2]
            Ty_l = F_l[m, j_f, 4]
        else:
            vy_r = 0.0
            Ty_r = 0.0
            for k_c in range(ny_c):
                w = P[j_f, k_c]
                vy_r += w * F_r[0, k_c, 0]
                Ty_r += w * F_r[0, k_c, 1]
            vx_l = 0.0
            vx_r = 0.0
            vy_l = F_l[m, j_f, 0]
            Tx_l = 0.0
            Tx_r = 0.0
            Ty_l = F_l[m, j_f, 1]

        if mode == 2:
            q_mx = zp * vx_l - Tx_l
            p_px = zp * vx_r + Tx_r
            eta_p = 0.5 * zp
            Phi_x = eta_p * (p_px / zp - q_mx / zp)
            Tx_m = Phi_x
            Tx_p = Phi_x
            Vx_m = (p_px - Tx_p) / zp
            Vx_p = (q_mx + Tx_m) / zp
        else:
            Tx_m = 0.0
            Tx_p = 0.0
            Vx_m = 0.0
            Vx_p = 0.0

        raw_sigma = -(Tx_m + friction_params[8, j_f])
        sigma_n = raw_sigma if raw_sigma > 0.0 else 0.0

        q_sy = zs * vy_l - Ty_l
        p_py = zs * vy_r + Ty_r
        eta_s = 0.5 * zs
        Phi_y = 0.5 * (p_py - q_sy)

        tau = friction_params[2, j_f]
        if fric_flag == FRIC_RS:
            r_nuc = math.fabs(Y_arr[j_f] - Y0)
            F_nuc = 0.0
            if r_nuc < rs_nucleation_radius:
                r2 = r_nuc * r_nuc
                rad2 = rs_nucleation_radius * rs_nucleation_radius
                F_nuc = math.exp(r2 / (r2 - rad2))
            G_nuc = 0.0
            if t > 0.0 and t < rs_nucleation_rise_time:
                t_shift = t - rs_nucleation_rise_time
                G_nuc = math.exp(
                    t_shift * t_shift
                    / (t * (t - 2.0 * rs_nucleation_rise_time))
                )
            elif t >= rs_nucleation_rise_time:
                G_nuc = 1.0
            tau = tau + rs_nucleation_stress * F_nuc * G_nuc * nuc_flag

        if fric_flag < FRIC_SW:
            vv = 0.0
            Tau_h = Phi_y + tau
        elif fric_flag == FRIC_SW:
            alp_s = friction_params[9, j_f]
            alp_d = friction_params[10, j_f]
            D_c_j = friction_params[11, j_f]
            Tau_lock = Phi_y + tau
            T_str = _tau_strength_sw(
                slip[j_f], alp_s, alp_d, sigma_n, D_c_j,
                friction_params[12, j_f])
            if Tau_lock >= T_str:
                vv = (Tau_lock - T_str) / eta_s
                Tau_h = Tau_lock - eta_s * vv
            else:
                vv = 0.0
                Tau_h = Tau_lock
        else:
            V0_j = friction_params[7, j_f]
            a_j = friction_params[5, j_f]
            vv_init = math.fabs(vy_r - vy_l)
            if vv_init < 1.0e-16:
                vv_init = 1.0e-16
            vv = _regula_falsi(vv_init, Phi_y + tau, eta_s, sigma_n,
                               psi[j_f], V0_j, a_j)
            Tau_h = (Phi_y + tau) - eta_s * vv

        Ty_m = Tau_h - tau
        Ty_p = Tau_h - tau
        Vy_m = (p_py - Ty_p) / zs - vv
        Vy_p = (q_sy + Ty_m) / zs + vv

        if mode == 2:
            px_l = 0.5 * (zp * vx_l + Tx_l)
            Px_hat = 0.5 * (zp * Vx_m + Tx_m)
            dP_l = px_l - Px_hat
            D_l[m, j_f, 0] -= inv_hx_l * (1.0 / rho) * dP_l
            D_l[m, j_f, 2] -= inv_hx_l * (twomulam / zp) * dP_l
            D_l[m, j_f, 3] -= inv_hx_l * (lam / zp) * dP_l
            py_l = 0.5 * (zs * vy_l + Ty_l)
            Py_hat = 0.5 * (zs * Vy_m + Ty_m)
            dS_l = py_l - Py_hat
            D_l[m, j_f, 1] -= inv_hx_l * (1.0 / rho) * dS_l
            D_l[m, j_f, 4] -= inv_hx_l * (mu / zs) * dS_l
        else:
            py_l = 0.5 * (zs * vy_l + Ty_l)
            Py_hat = 0.5 * (zs * Vy_m + Ty_m)
            dS_l = py_l - Py_hat
            D_l[m, j_f, 0] -= inv_hx_l * (1.0 / rho) * dS_l
            D_l[m, j_f, 1] -= inv_hx_l * (mu / zs) * dS_l

        if mode == 2:
            qx_r = 0.5 * (zp * vx_r - Tx_r)
            Qx_hat = 0.5 * (zp * Vx_p - Tx_p)
            dP_r = qx_r - Qx_hat
            pen_r[j_f, 0] = (1.0 / rho) * dP_r
            pen_r[j_f, 2] = (-twomulam / zp) * dP_r
            pen_r[j_f, 3] = (-lam / zp) * dP_r
            qy_r = 0.5 * (zs * vy_r - Ty_r)
            Qy_hat = 0.5 * (zs * Vy_p - Ty_p)
            dS_r = qy_r - Qy_hat
            pen_r[j_f, 1] = (1.0 / rho) * dS_r
            pen_r[j_f, 4] = (-mu / zs) * dS_r
        else:
            qy_r = 0.5 * (zs * vy_r - Ty_r)
            Qy_hat = 0.5 * (zs * Vy_p - Ty_p)
            dS_r = qy_r - Qy_hat
            pen_r[j_f, 0] = (1.0 / rho) * dS_r
            pen_r[j_f, 1] = (-mu / zs) * dS_r

        vv_abs = math.fabs(Vy_p - Vy_m)
        if fric_flag <= FRIC_NONE:
            dslip[j_f] = 0.0
            dpsi[j_f] = 0.0
        else:
            dslip[j_f] = vv_abs
            b_j = friction_params[6, j_f]
            V0_j = friction_params[7, j_f]
            L0_j = friction_params[3, j_f]
            f0_j = friction_params[4, j_f]
            dpsi[j_f] = (
                b_j * V0_j / L0_j * math.exp(-(psi[j_f] - f0_j) / b_j)
                - vv_abs * b_j / L0_j
            )

        fault_output0[j_f, 0] = math.fabs(Vx_p - Vx_m)
        fault_output0[j_f, 1] = vv_abs
        fault_output0[j_f, 2] = Tx_m + friction_params[8, j_f]
        fault_output0[j_f, 3] = Ty_m + tau


@njit(parallel=True, cache=True)
def _interface_kernel_ncf_restrict_2d(D_r, pen_r, R, ny_c, nf, inv_hx_r):
    """Restrict fine-grid coarse-side penalties to the coarse D_r array."""
    ny_f = pen_r.shape[0]
    for j_c in prange(ny_c):
        for k in range(nf):
            s = 0.0
            for j_f in range(ny_f):
                s += R[j_c, j_f] * pen_r[j_f, k]
            D_r[0, j_c, k] -= inv_hx_r * s


@njit(cache=True)
def _interface_kernel_ncf_2d(D_l, D_r, F_l, F_r,
                               slip, psi, dslip, dpsi,
                               friction_params, fault_output0,
                               P, R,
                               nx_l, ny_l, ny_r, nf, hx_l, hx_r,
                               rho, twomulam, mu,
                               mode, t, Y_arr, Y0,
                               fric_flag, nuc_flag,
                               rs_nucleation_radius,
                               rs_nucleation_stress,
                               rs_nucleation_rise_time):
    """Energy-stable SAT coupling for nonconforming y-grids (left = fine block).

    Left block has ny_l (fine), right block has ny_r (coarse).
    P[ny_l, ny_r] prolongs coarse to fine; R[ny_r, ny_l] restricts fine to coarse.
    Fault arrays live on the fine (left) grid.
    """
    pen_r = np.zeros((ny_l, nf), dtype=np.float64)
    _interface_kernel_ncf_fine_2d(
        D_l, F_l, F_r, pen_r,
        slip, psi, dslip, dpsi,
        friction_params, fault_output0,
        P, nx_l, ny_l, ny_r, nf, hx_l,
        rho, twomulam, mu,
        mode, t, Y_arr, Y0,
        fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time)
    _interface_kernel_ncf_restrict_2d(D_r, pen_r, R, ny_r, nf, 1.0 / hx_r)
