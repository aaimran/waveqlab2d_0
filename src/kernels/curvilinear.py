"""Mapped-grid elastic kernels and local-frame SAT/interface coupling."""

import math

import numpy as np
from numba import njit, prange

from .constants import FD_CENTRAL_CODE, FRIC_NONE, FRIC_RS, FRIC_SW
from .fd_dispatch import (
    boundary_weight_2d,
    derivative_x_2d,
    derivative_x_minus_2d,
    derivative_x_plus_2d,
    derivative_y_2d,
    derivative_y_minus_2d,
    derivative_y_plus_2d,
)
from .friction import _regula_falsi, _tau_strength_sw
from .rates import (
    _apply_pml_aux_2d,
    _apply_q_memory_side_mode_ii,
    _assemble_rates_asym_2d,
    _assemble_rates_upwind_asym_2d,
)


@njit(parallel=True, cache=True)
def transform_derivatives_2d(
        Dx, Dy, Dxi, Deta, J, x_xi, x_eta, y_xi, y_eta, nx, ny, nf):
    """Transform computational derivatives to physical x/y derivatives."""
    for i in prange(nx):
        for j in range(ny):
            inv_j = 1.0 / J[i, j]
            ax = y_eta[i, j] * inv_j
            bx = -y_xi[i, j] * inv_j
            ay = -x_eta[i, j] * inv_j
            by = x_xi[i, j] * inv_j
            for k in range(nf):
                q_xi = Dxi[i, j, k]
                q_eta = Deta[i, j, k]
                Dx[i, j, k] = ax * q_xi + bx * q_eta
                Dy[i, j, k] = ay * q_xi + by * q_eta


@njit(parallel=True, cache=True)
def transform_paired_derivatives_2d(
        Dpx, Dmx, Dpy, Dmy,
        Dxi_plus, Dxi_minus, Deta_plus, Deta_minus,
        J, x_xi, x_eta, y_xi, y_eta, nx, ny, nf):
    """Transform oriented derivative pairs while preserving upwind bias."""
    for i in prange(nx):
        for j in range(ny):
            inv_j = 1.0 / J[i, j]
            ax = y_eta[i, j] * inv_j
            bx = -y_xi[i, j] * inv_j
            ay = -x_eta[i, j] * inv_j
            by = x_xi[i, j] * inv_j
            for k in range(nf):
                xi_p = Dxi_plus[i, j, k]
                xi_m = Dxi_minus[i, j, k]
                eta_p = Deta_plus[i, j, k]
                eta_m = Deta_minus[i, j, k]

                Dpx[i, j, k] = (
                    ax * (xi_p if ax >= 0.0 else xi_m)
                    + bx * (eta_p if bx >= 0.0 else eta_m)
                )
                Dmx[i, j, k] = (
                    ax * (xi_m if ax >= 0.0 else xi_p)
                    + bx * (eta_m if bx >= 0.0 else eta_p)
                )
                Dpy[i, j, k] = (
                    ay * (xi_p if ay >= 0.0 else xi_m)
                    + by * (eta_p if by >= 0.0 else eta_m)
                )
                Dmy[i, j, k] = (
                    ay * (xi_m if ay >= 0.0 else xi_p)
                    + by * (eta_m if by >= 0.0 else eta_p)
                )


@njit(cache=True)
def _rotate_state_mode_ii(F, i, j, ex1, ey1, ex2, ey2):
    vx = F[i, j, 0]
    vy = F[i, j, 1]
    sxx = F[i, j, 2]
    syy = F[i, j, 3]
    sxy = F[i, j, 4]
    v1 = ex1 * vx + ey1 * vy
    v2 = ex2 * vx + ey2 * vy
    s11 = ex1 * ex1 * sxx + 2.0 * ex1 * ey1 * sxy + ey1 * ey1 * syy
    s22 = ex2 * ex2 * sxx + 2.0 * ex2 * ey2 * sxy + ey2 * ey2 * syy
    s12 = (
        ex1 * ex2 * sxx + ey1 * ey2 * syy
        + (ex1 * ey2 + ey1 * ex2) * sxy
    )
    return v1, v2, s11, s22, s12


@njit(cache=True)
def _add_rotated_rate_mode_ii(D, i, j, ex1, ey1, ex2, ey2,
                              dv1, dv2, ds11, ds22, ds12):
    D[i, j, 0] += ex1 * dv1 + ex2 * dv2
    D[i, j, 1] += ey1 * dv1 + ey2 * dv2
    D[i, j, 2] += (
        ex1 * ex1 * ds11 + ex2 * ex2 * ds22 + 2.0 * ex1 * ex2 * ds12)
    D[i, j, 3] += (
        ey1 * ey1 * ds11 + ey2 * ey2 * ds22 + 2.0 * ey1 * ey2 * ds12)
    D[i, j, 4] += (
        ex1 * ey1 * ds11 + ex2 * ey2 * ds22
        + (ex1 * ey2 + ex2 * ey1) * ds12)


@njit(cache=True)
def _local_bottom_sat_mode_ii(D, F, i, j, tx, ty, nx, ny,
                              rho, twomulam, mu, inv_h, reflection):
    """Apply the Cartesian bottom SAT in a local tangent/inward frame."""
    ix = -nx
    iy = -ny
    vt, vi, stt, sii, sti = _rotate_state_mode_ii(F, i, j, tx, ty, ix, iy)
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    pt = 0.5 * (zs * vt - sti)
    qt = 0.5 * (zs * vt + sti)
    pi = 0.5 * (zp * vi - sii)
    qi = 0.5 * (zp * vi + sii)
    sat_t = pt - reflection * qt
    sat_i = pi - reflection * qi
    dvt = -inv_h * sat_t / rho
    dvi = -inv_h * sat_i / rho
    dstt = inv_h * lam / zp * sat_i
    dsii = inv_h * twomulam / zp * sat_i
    dsti = inv_h * mu / zs * sat_t
    _add_rotated_rate_mode_ii(
        D, i, j, tx, ty, ix, iy, dvt, dvi, dstt, dsii, dsti)


@njit(cache=True)
def _local_bottom_sat_mode_iii(D, F, i, j, nx, ny, rho, mu, inv_h, reflection):
    """Apply anti-plane SAT using the traction resolved on the outward normal."""
    vz = F[i, j, 0]
    traction = nx * F[i, j, 1] + ny * F[i, j, 2]
    zs = math.sqrt(rho * mu)
    incoming = 0.5 * (zs * vz + traction)
    outgoing = 0.5 * (zs * vz - traction)
    sat = incoming - reflection * outgoing
    D[i, j, 0] -= inv_h * sat / rho
    stress_rate = -inv_h * mu / zs * sat
    D[i, j, 1] += nx * stress_rate
    D[i, j, 2] += ny * stress_rate


@njit(cache=True)
def apply_curvilinear_boundaries_2d(
        D, F, J, x_xi, x_eta, y_xi, y_eta,
        nx_grid, ny_grid, dxi, deta, order, fd_type_code, sbp_family_code,
        rho, twomulam, mu, mode, r_outer_x, r_surface, r_depth,
        outer_is_left):
    """Apply local-frame SAT penalties on outer, surface, and depth edges."""
    h_xi = boundary_weight_2d(order, dxi, fd_type_code, sbp_family_code)
    h_eta = boundary_weight_2d(order, deta, fd_type_code, sbp_family_code)
    outer_i = 0 if outer_is_left else nx_grid - 1
    for j in range(ny_grid):
        sx = x_eta[outer_i, j]
        sy = y_eta[outer_i, j]
        surface_j = math.sqrt(sx * sx + sy * sy)
        tx = sx / surface_j
        ty = sy / surface_j
        if outer_is_left:
            nx_out = -ty
            ny_out = tx
        else:
            nx_out = ty
            ny_out = -tx
        inv_h = surface_j / (h_xi * J[outer_i, j])
        if mode == 2:
            _local_bottom_sat_mode_ii(
                D, F, outer_i, j, tx, ty, nx_out, ny_out,
                rho, twomulam, mu, inv_h, r_outer_x)
        else:
            _local_bottom_sat_mode_iii(
                D, F, outer_i, j, nx_out, ny_out, rho, mu, inv_h, r_outer_x)

    for i in range(nx_grid):
        for j, reflection, is_surface in (
                (0, r_surface, True), (ny_grid - 1, r_depth, False)):
            sx = x_xi[i, j]
            sy = y_xi[i, j]
            surface_j = math.sqrt(sx * sx + sy * sy)
            tx = sx / surface_j
            ty = sy / surface_j
            nx_out = ty
            ny_out = -tx
            if not is_surface:
                nx_out = -nx_out
                ny_out = -ny_out
            inv_h = surface_j / (h_eta * J[i, j])
            if mode == 2:
                _local_bottom_sat_mode_ii(
                    D, F, i, j, tx, ty, nx_out, ny_out,
                    rho, twomulam, mu, inv_h, reflection)
            else:
                _local_bottom_sat_mode_iii(
                    D, F, i, j, nx_out, ny_out, rho, mu, inv_h, reflection)


@njit(cache=True)
def apply_curvilinear_interface_2d(
        D_l, D_r, F_l, F_r, slip, psi, dslip, dpsi,
        friction_params, fault_output0, fault_coordinate, center, t,
        fault_nx, fault_ny, fault_tx, fault_ty,
        J_l, J_r, x_eta_l, y_eta_l, x_eta_r, y_eta_r,
        nx_l, ny_grid, dxi_l, dxi_r, order, fd_type_code, sbp_family_code,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time):
    """Apply conforming curved-interface SAT and local-frame friction."""
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    h_l = boundary_weight_2d(order, dxi_l, fd_type_code, sbp_family_code)
    h_r = boundary_weight_2d(order, dxi_r, fd_type_code, sbp_family_code)
    il = nx_l - 1

    for j in range(ny_grid):
        nxv = fault_nx[j]
        nyv = fault_ny[j]
        tx = fault_tx[j]
        ty = fault_ty[j]
        sj_l = math.sqrt(x_eta_l[il, j] ** 2 + y_eta_l[il, j] ** 2)
        sj_r = math.sqrt(x_eta_r[0, j] ** 2 + y_eta_r[0, j] ** 2)
        inv_h_l = sj_l / (h_l * J_l[il, j])
        inv_h_r = sj_r / (h_r * J_r[0, j])

        if mode == 2:
            vn_l, vt_l, snn_l, stt_l, snt_l = _rotate_state_mode_ii(
                F_l, il, j, nxv, nyv, tx, ty)
            vn_r, vt_r, snn_r, stt_r, snt_r = _rotate_state_mode_ii(
                F_r, 0, j, nxv, nyv, tx, ty)
            qn = zp * vn_l - snn_l
            pn = zp * vn_r + snn_r
            phi_n = 0.5 * (pn - qn)
            snn_hat = phi_n
            vn_hat_l = (pn - snn_hat) / zp
            vn_hat_r = (qn + snn_hat) / zp
            raw_sigma = -(snn_hat + friction_params[8, j])
            sigma_n = max(raw_sigma, 0.0)

            qt = zs * vt_l - snt_l
            pt = zs * vt_r + snt_r
            phi_t = 0.5 * (pt - qt)
            tau = friction_params[2, j]
            if fric_flag == FRIC_RS:
                radius = abs(fault_coordinate[j] - center)
                spatial = 0.0
                if radius < rs_nucleation_radius:
                    r2 = radius * radius
                    rr = rs_nucleation_radius * rs_nucleation_radius
                    spatial = math.exp(r2 / (r2 - rr))
                temporal = 0.0
                if 0.0 < t < rs_nucleation_rise_time:
                    shifted = t - rs_nucleation_rise_time
                    temporal = math.exp(
                        shifted * shifted / (t * (t - 2.0 * rs_nucleation_rise_time)))
                elif t >= rs_nucleation_rise_time:
                    temporal = 1.0
                tau += rs_nucleation_stress * spatial * temporal * nuc_flag

            if fric_flag < FRIC_SW:
                vv = 0.0
                shear_hat = phi_t + tau
            elif fric_flag == FRIC_SW:
                lock = phi_t + tau
                strength = _tau_strength_sw(
                    slip[j], friction_params[9, j], friction_params[10, j],
                    sigma_n, friction_params[11, j], friction_params[12, j])
                vv = max((lock - strength) / (0.5 * zs), 0.0)
                shear_hat = lock - 0.5 * zs * vv
            else:
                vv0 = max(abs(vt_r - vt_l), 1.0e-16)
                vv = _regula_falsi(
                    vv0, phi_t + tau, 0.5 * zs, sigma_n,
                    psi[j], friction_params[7, j], friction_params[5, j])
                shear_hat = phi_t + tau - 0.5 * zs * vv

            snt_hat = shear_hat - tau
            vt_hat_l = (pt - snt_hat) / zs - vv
            vt_hat_r = (qt + snt_hat) / zs + vv

            pn_l = 0.5 * (zp * vn_l + snn_l)
            pn_hat_l = 0.5 * (zp * vn_hat_l + snn_hat)
            dn_l = pn_l - pn_hat_l
            pt_l = 0.5 * (zs * vt_l + snt_l)
            pt_hat_l = 0.5 * (zs * vt_hat_l + snt_hat)
            dt_l = pt_l - pt_hat_l
            _add_rotated_rate_mode_ii(
                D_l, il, j, nxv, nyv, tx, ty,
                -inv_h_l * dn_l / rho,
                -inv_h_l * dt_l / rho,
                -inv_h_l * twomulam / zp * dn_l,
                -inv_h_l * lam / zp * dn_l,
                -inv_h_l * mu / zs * dt_l)

            qn_r = 0.5 * (zp * vn_r - snn_r)
            qn_hat_r = 0.5 * (zp * vn_hat_r - snn_hat)
            dn_r = qn_r - qn_hat_r
            qt_r = 0.5 * (zs * vt_r - snt_r)
            qt_hat_r = 0.5 * (zs * vt_hat_r - snt_hat)
            dt_r = qt_r - qt_hat_r
            _add_rotated_rate_mode_ii(
                D_r, 0, j, nxv, nyv, tx, ty,
                -inv_h_r * dn_r / rho,
                -inv_h_r * dt_r / rho,
                inv_h_r * twomulam / zp * dn_r,
                inv_h_r * lam / zp * dn_r,
                inv_h_r * mu / zs * dt_r)

            slip_rate = abs(vt_hat_r - vt_hat_l)
            dslip[j] = slip_rate if fric_flag > FRIC_NONE else 0.0
            if fric_flag > FRIC_NONE:
                b = friction_params[6, j]
                dpsi[j] = (
                    b * friction_params[7, j] / friction_params[3, j]
                    * math.exp(-(psi[j] - friction_params[4, j]) / b)
                    - slip_rate * b / friction_params[3, j])
            else:
                dpsi[j] = 0.0
            fault_output0[j, 0] = abs(vn_hat_r - vn_hat_l)
            fault_output0[j, 1] = slip_rate
            fault_output0[j, 2] = snn_hat + friction_params[8, j]
            fault_output0[j, 3] = snt_hat + tau
        else:
            vz_l = F_l[il, j, 0]
            vz_r = F_r[0, j, 0]
            tz_l = nxv * F_l[il, j, 1] + nyv * F_l[il, j, 2]
            tz_r = nxv * F_r[0, j, 1] + nyv * F_r[0, j, 2]
            q = zs * vz_l - tz_l
            p = zs * vz_r + tz_r
            phi = 0.5 * (p - q)
            tau = friction_params[2, j]
            if fric_flag < FRIC_SW:
                vv = 0.0
                traction_hat = phi + tau
            elif fric_flag == FRIC_SW:
                lock = phi + tau
                strength = _tau_strength_sw(
                    slip[j], friction_params[9, j], friction_params[10, j],
                    max(-friction_params[8, j], 0.0), friction_params[11, j],
                    friction_params[12, j])
                vv = max((lock - strength) / (0.5 * zs), 0.0)
                traction_hat = lock - 0.5 * zs * vv
            else:
                vv0 = max(abs(vz_r - vz_l), 1.0e-16)
                vv = _regula_falsi(
                    vv0, phi + tau, 0.5 * zs, max(-friction_params[8, j], 0.0),
                    psi[j], friction_params[7, j], friction_params[5, j])
                traction_hat = phi + tau - 0.5 * zs * vv
            tz_hat = traction_hat - tau
            vz_hat_l = (p - tz_hat) / zs - vv
            vz_hat_r = (q + tz_hat) / zs + vv
            dl = 0.5 * (zs * vz_l + tz_l) - 0.5 * (zs * vz_hat_l + tz_hat)
            dr = 0.5 * (zs * vz_r - tz_r) - 0.5 * (zs * vz_hat_r - tz_hat)
            D_l[il, j, 0] -= inv_h_l * dl / rho
            D_l[il, j, 1] -= inv_h_l * nxv * mu / zs * dl
            D_l[il, j, 2] -= inv_h_l * nyv * mu / zs * dl
            D_r[0, j, 0] -= inv_h_r * dr / rho
            D_r[0, j, 1] += inv_h_r * nxv * mu / zs * dr
            D_r[0, j, 2] += inv_h_r * nyv * mu / zs * dr
            slip_rate = abs(vz_hat_r - vz_hat_l)
            dslip[j] = slip_rate if fric_flag > FRIC_NONE else 0.0
            dpsi[j] = 0.0
            fault_output0[j, 0] = 0.0
            fault_output0[j, 1] = slip_rate
            fault_output0[j, 2] = 0.0
            fault_output0[j, 3] = tz_hat + tau


@njit(cache=True)
def inject_mapped_source_2d(
        D_l, D_r, X_l, Y_l, X_r, Y_r, t, x0, y0, t0, duration, moment,
        source_moment, source_type):
    """Inject a physical-coordinate Gaussian source on a mapped grid."""
    if moment == 0.0:
        return
    sigma = 0.0
    for X, Y in ((X_l, Y_l), (X_r, Y_r)):
        for i in range(X.shape[0] - 1):
            for j in range(X.shape[1] - 1):
                distance = math.hypot(X[i + 1, j] - X[i, j], Y[i + 1, j] - Y[i, j])
                if sigma == 0.0 or distance < sigma:
                    sigma = distance
                distance = math.hypot(X[i, j + 1] - X[i, j], Y[i, j + 1] - Y[i, j])
                if distance < sigma:
                    sigma = distance
    sigma = max(2.0 * sigma, 1.0e-12)
    if source_type == 1:
        ft = 0.0
        if abs(t - t0) <= 0.5 * duration:
            ft = (1.0 / duration) * (1.0 + math.cos(2.0 * math.pi * (t - t0) / duration))
    else:
        ft = (
            1.0 / math.sqrt(2.0 * math.pi * duration * duration)
            * math.exp(-((t - t0) ** 2) / (2.0 * duration * duration)))
    norm = 1.0 / (2.0 * math.pi * sigma * sigma)
    for D, X, Y in ((D_l, X_l, Y_l), (D_r, X_r, Y_r)):
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                r2 = (X[i, j] - x0) ** 2 + (Y[i, j] - y0) ** 2
                value = moment * norm * math.exp(-0.5 * r2 / (sigma * sigma)) * ft
                for k in range(D.shape[2]):
                    D[i, j, k] += source_moment[k] * value


def curvilinear_rate(
        D_l, D_r, F_l, F_r, slip, psi, dslip, dpsi, fault_output0,
        friction_params, fault_coordinate, center, t, geometry,
        order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source, q_state=None, pml_state=None):
    """Evaluate a mapped elastic/Q/PML rate for one RK stage."""
    nx_l, ny, nf = F_l.shape
    nx_r = F_r.shape[0]
    dxi_l = 1.0 / (nx_l - 1)
    dxi_r = 1.0 / (nx_r - 1)
    deta = 1.0 / (ny - 1)
    if fd_type_code == FD_CENTRAL_CODE:
        Dxi_l = np.empty_like(F_l)
        Deta_l = np.empty_like(F_l)
        Dxi_r = np.empty_like(F_r)
        Deta_r = np.empty_like(F_r)
        Dx_l = np.empty_like(F_l)
        Dy_l = np.empty_like(F_l)
        Dx_r = np.empty_like(F_r)
        Dy_r = np.empty_like(F_r)
        _central_computational_derivatives(
            Dxi_l, Deta_l, F_l, nx_l, ny, nf, dxi_l, deta,
            order, fd_type_code, sbp_family_code)
        _central_computational_derivatives(
            Dxi_r, Deta_r, F_r, nx_r, ny, nf, dxi_r, deta,
            order, fd_type_code, sbp_family_code)
        transform_derivatives_2d(
            Dx_l, Dy_l, Dxi_l, Deta_l, geometry.J_l,
            geometry.x_xi_l, geometry.x_eta_l, geometry.y_xi_l, geometry.y_eta_l,
            nx_l, ny, nf)
        transform_derivatives_2d(
            Dx_r, Dy_r, Dxi_r, Deta_r, geometry.J_r,
            geometry.x_xi_r, geometry.x_eta_r, geometry.y_xi_r, geometry.y_eta_r,
            nx_r, ny, nf)
    else:
        paired_l = _paired_physical_derivatives(
            F_l, geometry.J_l,
            geometry.x_xi_l, geometry.x_eta_l, geometry.y_xi_l, geometry.y_eta_l,
            nx_l, ny, nf, dxi_l, deta, order, fd_type_code, sbp_family_code)
        paired_r = _paired_physical_derivatives(
            F_r, geometry.J_r,
            geometry.x_xi_r, geometry.x_eta_r, geometry.y_xi_r, geometry.y_eta_r,
            nx_r, ny, nf, dxi_r, deta, order, fd_type_code, sbp_family_code)
        Dx_l = 0.5 * (paired_l[0] + paired_l[1])
        Dy_l = 0.5 * (paired_l[2] + paired_l[3])
        Dx_r = 0.5 * (paired_r[0] + paired_r[1])
        Dy_r = 0.5 * (paired_r[2] + paired_r[3])
    if pml_state is not None:
        aux_l, aux_r, aux_rate_l, aux_rate_r, sigma_x_l, sigma_x_r, sigma_y = pml_state
        _apply_pml_aux_2d(
            Dx_l, Dy_l, aux_l, aux_rate_l, sigma_x_l, sigma_y, nx_l, ny, nf)
        _apply_pml_aux_2d(
            Dx_r, Dy_r, aux_r, aux_rate_r, sigma_x_r, sigma_y, nx_r, ny, nf)
        if fd_type_code != FD_CENTRAL_CODE:
            _apply_average_correction_to_pairs(Dx_l, Dy_l, paired_l)
            _apply_average_correction_to_pairs(Dx_r, Dy_r, paired_r)
    if fd_type_code == FD_CENTRAL_CODE:
        _assemble_rates_asym_2d(
            D_l, D_r, Dx_l, Dy_l, Dx_r, Dy_r,
            rho, twomulam, mu, nx_l, nx_r, ny, mode)
    else:
        _assemble_rates_upwind_asym_2d(
            D_l, D_r, *paired_l, *paired_r,
            rho, twomulam, mu, nx_l, nx_r, ny, mode)
    if q_state is not None:
        (q_l, q_r, q_rate_l, q_rate_r, q_id_l, q_id_r,
         tau_p, weight_p, tau_s, weight_s, n_mech, storage_code) = q_state
        _apply_q_memory_side_mode_ii(
            D_l, q_l, q_rate_l, q_id_l, tau_p, weight_p, tau_s, weight_s,
            nx_l, ny, n_mech, storage_code)
        _apply_q_memory_side_mode_ii(
            D_r, q_r, q_rate_r, q_id_r, tau_p, weight_p, tau_s, weight_s,
            nx_r, ny, n_mech, storage_code)
    if source is not None:
        inject_mapped_source_2d(
            D_l, D_r, geometry.X_l, geometry.Y_l, geometry.X_r, geometry.Y_r,
            t, source.x0, source.y0, source.t0, source.duration, source.moment,
            source.moment_tensor, source.type_flag)
    apply_curvilinear_interface_2d(
        D_l, D_r, F_l, F_r, slip, psi, dslip, dpsi,
        friction_params, fault_output0, fault_coordinate, center, t,
        geometry.fault_nx, geometry.fault_ny, geometry.fault_tx, geometry.fault_ty,
        geometry.J_l, geometry.J_r,
        geometry.x_eta_l, geometry.y_eta_l, geometry.x_eta_r, geometry.y_eta_r,
        nx_l, ny, dxi_l, dxi_r, order, fd_type_code, sbp_family_code,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time)
    apply_curvilinear_boundaries_2d(
        D_l, F_l, geometry.J_l,
        geometry.x_xi_l, geometry.x_eta_l, geometry.y_xi_l, geometry.y_eta_l,
        nx_l, ny, dxi_l, deta, order, fd_type_code, sbp_family_code,
        rho, twomulam, mu, mode, r_l[0], r_l[2], r_l[3], True)
    apply_curvilinear_boundaries_2d(
        D_r, F_r, geometry.J_r,
        geometry.x_xi_r, geometry.x_eta_r, geometry.y_xi_r, geometry.y_eta_r,
        nx_r, ny, dxi_r, deta, order, fd_type_code, sbp_family_code,
        rho, twomulam, mu, mode, r_r[0], r_r[2], r_r[3], False)


def _central_computational_derivatives(
        Dxi, Deta, F, nx, ny, nf, dxi, deta, order, fd_type_code, sbp_family_code):
    derivative_x_2d(
        Dxi, F, nx, ny, nf, dxi, order, fd_type_code, sbp_family_code)
    derivative_y_2d(
        Deta, F, nx, ny, nf, deta, order, fd_type_code, sbp_family_code)


def _paired_physical_derivatives(
        F, J, x_xi, x_eta, y_xi, y_eta,
        nx, ny, nf, dxi, deta, order, fd_type_code, sbp_family_code):
    xi_plus = np.empty_like(F)
    xi_minus = np.empty_like(F)
    eta_plus = np.empty_like(F)
    eta_minus = np.empty_like(F)
    derivative_x_plus_2d(
        xi_plus, F, nx, ny, nf, dxi, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(
        xi_minus, F, nx, ny, nf, dxi, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(
        eta_plus, F, nx, ny, nf, deta, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(
        eta_minus, F, nx, ny, nf, deta, order, fd_type_code, sbp_family_code)
    outputs = tuple(np.empty_like(F) for _ in range(4))
    transform_paired_derivatives_2d(
        outputs[0], outputs[1], outputs[2], outputs[3],
        xi_plus, xi_minus, eta_plus, eta_minus,
        J, x_xi, x_eta, y_xi, y_eta, nx, ny, nf)
    return outputs


def _apply_average_correction_to_pairs(Dx, Dy, paired):
    """Apply PML average-derivative corrections without changing pair bias."""
    correction_x = Dx - 0.5 * (paired[0] + paired[1])
    correction_y = Dy - 0.5 * (paired[2] + paired[3])
    paired[0][:, :, :] += correction_x
    paired[1][:, :, :] += correction_x
    paired[2][:, :, :] += correction_y
    paired[3][:, :, :] += correction_y


def rk4_step_curvilinear(
        F_l, F_r, slip, psi, friction_params, fault_coordinate, center, t, dt,
        geometry, order, fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source, fault_output0, q_data=None, pml_data=None):
    """Classical RK4 for mapped geometry, including optional Q and PML state."""
    base = [F_l, F_r, slip, psi]
    if pml_data is not None:
        base.extend([pml_data[0], pml_data[1]])
    if q_data is not None:
        base.extend([q_data[0], q_data[1]])

    stages = []
    stage_states = base
    for stage, (time_shift, factor) in enumerate(((0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (1.0, 0.0))):
        if stage == 0:
            stage_states = base
        else:
            previous = stages[-1]
            stage_states = [
                original + dt * factor * rate
                for original, rate in zip(base, previous, strict=True)
            ]
        sf_l, sf_r, sslip, spsi = stage_states[:4]
        cursor = 4
        saux = None
        if pml_data is not None:
            saux = stage_states[cursor:cursor + 2]
            cursor += 2
        sq = None
        if q_data is not None:
            sq = stage_states[cursor:cursor + 2]
        rates = [
            np.empty_like(sf_l), np.empty_like(sf_r),
            np.empty_like(sslip), np.empty_like(spsi),
        ]
        cursor = 4
        pml_state = None
        if pml_data is not None:
            rates.extend([np.empty_like(saux[0]), np.empty_like(saux[1])])
            pml_state = (
                saux[0], saux[1], rates[cursor], rates[cursor + 1],
                pml_data[2], pml_data[3], pml_data[4])
            cursor += 2
        q_state = None
        if q_data is not None:
            rates.extend([np.empty_like(sq[0]), np.empty_like(sq[1])])
            q_state = (
                sq[0], sq[1], rates[cursor], rates[cursor + 1],
                q_data[2], q_data[3], q_data[4], q_data[5], q_data[6], q_data[7],
                q_data[8], q_data[9])
        fo = fault_output0 if stage == 0 else np.empty_like(fault_output0)
        curvilinear_rate(
            rates[0], rates[1], sf_l, sf_r, sslip, spsi, rates[2], rates[3], fo,
            friction_params, fault_coordinate, center, t + time_shift * dt, geometry,
            order, fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source, q_state=q_state, pml_state=pml_state)
        stages.append(rates)

    for index, target in enumerate(base):
        target += dt / 6.0 * (
            stages[0][index] + 2.0 * stages[1][index]
            + 2.0 * stages[2][index] + stages[3][index])
