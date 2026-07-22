"""Coupled TPV105 strong-RS and thermal-pressurization RK kernels for all FD variants."""

import math

import numpy as np
from numba import njit, prange

from .constants import FD_CENTRAL_CODE
from .rates import (
    elastic_rate_2d,
    elastic_rate_asym_2d,
    elastic_rate_paired_2d,
    elastic_rate_paired_asym_2d,
    elastic_rate_paired_pml_2d,
    elastic_rate_paired_pml_asym_2d,
    elastic_rate_paired_pml_q_2d,
    elastic_rate_paired_q_2d,
    elastic_rate_pml_2d,
    elastic_rate_pml_asym_2d,
    elastic_rate_pml_q_2d,
    elastic_rate_q_2d,
)


@njit(cache=True)
def _log_sinh_positive(value):
    if value > 40.0:
        return value - math.log(2.0)
    if value < 1.0e-12:
        return math.log(value)
    return math.log(math.sinh(value))


@njit(parallel=True, cache=True)
def thermal_rates(
        dtemperature, dpressure, temperature, pressure,
        fault_output, psi, dpsi, friction_params, vw,
        gaussian, alpha_th, alpha_hy, pressurization, dz):
    """Compute strong slip-law state evolution and normal diffusion rates."""
    ny, nz = temperature.shape
    inv_dz2 = 1.0 / (dz * dz)
    for j in prange(ny):
        velocity = fault_output[j, 1]
        velocity_eval = velocity if velocity > 1.0e-30 else 1.0e-30
        a = friction_params[5, j]
        b = friction_params[6, j]
        f0 = friction_params[4, j]
        v0 = friction_params[7, j]
        length = friction_params[3, j]
        fw = friction_params[9, j]
        f_lv = f0 - (b - a) * math.log(velocity_eval / v0)
        ratio = velocity_eval / vw[j]
        f_ss = fw + (f_lv - fw) / ((1.0 + ratio**8) ** 0.125)
        psi_ss = a * (
            math.log(2.0 * v0 / velocity_eval)
            + _log_sinh_positive(f_ss / a))
        dpsi[j] = -(velocity / length) * (psi[j] - psi_ss)

        heat_rate = math.fabs(fault_output[j, 3] * velocity)
        for k in range(nz):
            if k == nz - 1:
                dtemperature[j, k] = 0.0
                dpressure[j, k] = 0.0
                continue
            if k == 0:
                t_second = 2.0 * (temperature[j, 1] - temperature[j, 0]) * inv_dz2
                p_second = 2.0 * (pressure[j, 1] - pressure[j, 0]) * inv_dz2
            else:
                t_second = (
                    temperature[j, k + 1] - 2.0 * temperature[j, k]
                    + temperature[j, k - 1]) * inv_dz2
                p_second = (
                    pressure[j, k + 1] - 2.0 * pressure[j, k]
                    + pressure[j, k - 1]) * inv_dz2
            t_rate = alpha_th * t_second + heat_rate * gaussian[k]
            dtemperature[j, k] = t_rate
            dpressure[j, k] = alpha_hy * p_second + pressurization * t_rate


# ---------------------------------------------------------------------------
# PML symmetric (central + paired dispatch via fd_type_code)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tp_rate(
        D_l, D_r, aux_rate_l, aux_rate_r, dslip, dpsi,
        dtemperature, dpressure, fault_output,
        F_l, F_r, aux_l, aux_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y):
    stage_params = friction_params.copy()
    for j in range(ny):
        effective = total_normal[j] - pressure[j, 0]
        if effective < 0.1:
            effective = 0.1
        stage_params[8, j] = -effective

    if fd_type_code == FD_CENTRAL_CODE:
        elastic_rate_pml_2d(
            D_l, D_r, aux_rate_l, aux_rate_r,
            F_l, F_r, aux_l, aux_r, slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            sigma_x_l, sigma_x_r, sigma_y)
    else:
        elastic_rate_paired_pml_2d(
            D_l, D_r, aux_rate_l, aux_rate_r,
            F_l, F_r, aux_l, aux_r, slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            sigma_x_l, sigma_x_r, sigma_y)
    thermal_rates(
        dtemperature, dpressure, temperature, pressure,
        fault_output, psi, dpsi, stage_params, vw,
        gaussian, alpha_th, alpha_hy, pressurization, dz)


@njit(cache=True)
def rk4_step_pml_tp_2d(
        F_l, F_r, aux_l, aux_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, dt, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y, fault_output0):
    """RK4 for elastodynamics, PML, strong RS, temperature, and pressure."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_aux_l = np.empty_like(aux_l)
    k1_aux_r = np.empty_like(aux_r)
    k1_slip = np.empty_like(slip)
    k1_psi = np.empty_like(psi)
    k1_temperature = np.empty_like(temperature)
    k1_pressure = np.empty_like(pressure)
    fo1 = np.empty((ny, 6))
    _tp_rate(
        k1_l, k1_r, k1_aux_l, k1_aux_r, k1_slip, k1_psi,
        k1_temperature, k1_pressure, fo1,
        F_l, F_r, aux_l, aux_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_aux_l = np.empty_like(aux_l)
    k2_aux_r = np.empty_like(aux_r)
    k2_slip = np.empty_like(slip)
    k2_psi = np.empty_like(psi)
    k2_temperature = np.empty_like(temperature)
    k2_pressure = np.empty_like(pressure)
    fo2 = np.empty((ny, 6))
    _tp_rate(
        k2_l, k2_r, k2_aux_l, k2_aux_r, k2_slip, k2_psi,
        k2_temperature, k2_pressure, fo2,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        aux_l + 0.5 * dt * k1_aux_l, aux_r + 0.5 * dt * k1_aux_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        temperature + 0.5 * dt * k1_temperature,
        pressure + 0.5 * dt * k1_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_aux_l = np.empty_like(aux_l)
    k3_aux_r = np.empty_like(aux_r)
    k3_slip = np.empty_like(slip)
    k3_psi = np.empty_like(psi)
    k3_temperature = np.empty_like(temperature)
    k3_pressure = np.empty_like(pressure)
    fo3 = np.empty((ny, 6))
    _tp_rate(
        k3_l, k3_r, k3_aux_l, k3_aux_r, k3_slip, k3_psi,
        k3_temperature, k3_pressure, fo3,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        aux_l + 0.5 * dt * k2_aux_l, aux_r + 0.5 * dt * k2_aux_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        temperature + 0.5 * dt * k2_temperature,
        pressure + 0.5 * dt * k2_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_aux_l = np.empty_like(aux_l)
    k4_aux_r = np.empty_like(aux_r)
    k4_slip = np.empty_like(slip)
    k4_psi = np.empty_like(psi)
    k4_temperature = np.empty_like(temperature)
    k4_pressure = np.empty_like(pressure)
    fo4 = np.empty((ny, 6))
    _tp_rate(
        k4_l, k4_r, k4_aux_l, k4_aux_r, k4_slip, k4_psi,
        k4_temperature, k4_pressure, fo4,
        F_l + dt * k3_l, F_r + dt * k3_r,
        aux_l + dt * k3_aux_l, aux_r + dt * k3_aux_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        temperature + dt * k3_temperature,
        pressure + dt * k3_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + dt, nx, ny, nf, dx, dy, order,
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
    temperature += c * (
        k1_temperature + 2.0 * k2_temperature + 2.0 * k3_temperature
        + k4_temperature)
    pressure += c * (
        k1_pressure + 2.0 * k2_pressure + 2.0 * k3_pressure + k4_pressure)
    fault_output0[:, :] = fo4[:, :]


# ---------------------------------------------------------------------------
# SAT symmetric (central + paired dispatch via fd_type_code)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tp_rate_sat_2d(
        D_l, D_r, dslip, dpsi,
        dtemperature, dpressure, fault_output,
        F_l, F_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    stage_params = friction_params.copy()
    for j in range(ny):
        effective = total_normal[j] - pressure[j, 0]
        if effective < 0.1:
            effective = 0.1
        stage_params[8, j] = -effective
    if fd_type_code == FD_CENTRAL_CODE:
        elastic_rate_2d(
            D_l, D_r,
            F_l, F_r, slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    else:
        elastic_rate_paired_2d(
            D_l, D_r,
            F_l, F_r, slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    thermal_rates(
        dtemperature, dpressure, temperature, pressure,
        fault_output, psi, dpsi, stage_params, vw,
        gaussian, alpha_th, alpha_hy, pressurization, dz)


@njit(cache=True)
def rk4_step_sat_tp_2d(
        F_l, F_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, dt, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        fault_output0):
    """RK4 for SAT elastodynamics, strong RS, temperature, and pressure."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_slip = np.empty_like(slip)
    k1_psi = np.empty_like(psi)
    k1_temperature = np.empty_like(temperature)
    k1_pressure = np.empty_like(pressure)
    fo1 = np.empty((ny, 6))
    _tp_rate_sat_2d(
        k1_l, k1_r, k1_slip, k1_psi,
        k1_temperature, k1_pressure, fo1,
        F_l, F_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_slip = np.empty_like(slip)
    k2_psi = np.empty_like(psi)
    k2_temperature = np.empty_like(temperature)
    k2_pressure = np.empty_like(pressure)
    fo2 = np.empty((ny, 6))
    _tp_rate_sat_2d(
        k2_l, k2_r, k2_slip, k2_psi,
        k2_temperature, k2_pressure, fo2,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        temperature + 0.5 * dt * k1_temperature,
        pressure + 0.5 * dt * k1_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_slip = np.empty_like(slip)
    k3_psi = np.empty_like(psi)
    k3_temperature = np.empty_like(temperature)
    k3_pressure = np.empty_like(pressure)
    fo3 = np.empty((ny, 6))
    _tp_rate_sat_2d(
        k3_l, k3_r, k3_slip, k3_psi,
        k3_temperature, k3_pressure, fo3,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        temperature + 0.5 * dt * k2_temperature,
        pressure + 0.5 * dt * k2_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_slip = np.empty_like(slip)
    k4_psi = np.empty_like(psi)
    k4_temperature = np.empty_like(temperature)
    k4_pressure = np.empty_like(pressure)
    fo4 = np.empty((ny, 6))
    _tp_rate_sat_2d(
        k4_l, k4_r, k4_slip, k4_psi,
        k4_temperature, k4_pressure, fo4,
        F_l + dt * k3_l, F_r + dt * k3_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        temperature + dt * k3_temperature,
        pressure + dt * k3_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
    temperature += c * (
        k1_temperature + 2.0 * k2_temperature + 2.0 * k3_temperature
        + k4_temperature)
    pressure += c * (
        k1_pressure + 2.0 * k2_pressure + 2.0 * k3_pressure + k4_pressure)
    fault_output0[:, :] = fo4[:, :]


# ---------------------------------------------------------------------------
# PML asymmetric (central + paired dispatch via fd_type_code)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tp_rate_pml_asym_2d(
        D_l, D_r, aux_rate_l, aux_rate_r, dslip, dpsi,
        dtemperature, dpressure, fault_output,
        F_l, F_r, aux_l, aux_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y):
    stage_params = friction_params.copy()
    for j in range(ny):
        effective = total_normal[j] - pressure[j, 0]
        if effective < 0.1:
            effective = 0.1
        stage_params[8, j] = -effective
    if fd_type_code == FD_CENTRAL_CODE:
        elastic_rate_pml_asym_2d(
            D_l, D_r, aux_rate_l, aux_rate_r,
            F_l, F_r, aux_l, aux_r, slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t,
            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            sigma_x_l, sigma_x_r, sigma_y)
    else:
        elastic_rate_paired_pml_asym_2d(
            D_l, D_r, aux_rate_l, aux_rate_r,
            F_l, F_r, aux_l, aux_r, slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t,
            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            sigma_x_l, sigma_x_r, sigma_y)
    thermal_rates(
        dtemperature, dpressure, temperature, pressure,
        fault_output, psi, dpsi, stage_params, vw,
        gaussian, alpha_th, alpha_hy, pressurization, dz)


@njit(cache=True)
def rk4_step_pml_asym_tp_2d(
        F_l, F_r, aux_l, aux_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y, fault_output0):
    """RK4 for asymmetric PML elastodynamics, strong RS, temperature, and pressure."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_aux_l = np.empty_like(aux_l)
    k1_aux_r = np.empty_like(aux_r)
    k1_slip = np.empty_like(slip)
    k1_psi = np.empty_like(psi)
    k1_temperature = np.empty_like(temperature)
    k1_pressure = np.empty_like(pressure)
    fo1 = np.empty((ny, 6))
    _tp_rate_pml_asym_2d(
        k1_l, k1_r, k1_aux_l, k1_aux_r, k1_slip, k1_psi,
        k1_temperature, k1_pressure, fo1,
        F_l, F_r, aux_l, aux_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_aux_l = np.empty_like(aux_l)
    k2_aux_r = np.empty_like(aux_r)
    k2_slip = np.empty_like(slip)
    k2_psi = np.empty_like(psi)
    k2_temperature = np.empty_like(temperature)
    k2_pressure = np.empty_like(pressure)
    fo2 = np.empty((ny, 6))
    _tp_rate_pml_asym_2d(
        k2_l, k2_r, k2_aux_l, k2_aux_r, k2_slip, k2_psi,
        k2_temperature, k2_pressure, fo2,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        aux_l + 0.5 * dt * k1_aux_l, aux_r + 0.5 * dt * k1_aux_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        temperature + 0.5 * dt * k1_temperature,
        pressure + 0.5 * dt * k1_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_aux_l = np.empty_like(aux_l)
    k3_aux_r = np.empty_like(aux_r)
    k3_slip = np.empty_like(slip)
    k3_psi = np.empty_like(psi)
    k3_temperature = np.empty_like(temperature)
    k3_pressure = np.empty_like(pressure)
    fo3 = np.empty((ny, 6))
    _tp_rate_pml_asym_2d(
        k3_l, k3_r, k3_aux_l, k3_aux_r, k3_slip, k3_psi,
        k3_temperature, k3_pressure, fo3,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        aux_l + 0.5 * dt * k2_aux_l, aux_r + 0.5 * dt * k2_aux_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        temperature + 0.5 * dt * k2_temperature,
        pressure + 0.5 * dt * k2_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_aux_l = np.empty_like(aux_l)
    k4_aux_r = np.empty_like(aux_r)
    k4_slip = np.empty_like(slip)
    k4_psi = np.empty_like(psi)
    k4_temperature = np.empty_like(temperature)
    k4_pressure = np.empty_like(pressure)
    fo4 = np.empty((ny, 6))
    _tp_rate_pml_asym_2d(
        k4_l, k4_r, k4_aux_l, k4_aux_r, k4_slip, k4_psi,
        k4_temperature, k4_pressure, fo4,
        F_l + dt * k3_l, F_r + dt * k3_r,
        aux_l + dt * k3_aux_l, aux_r + dt * k3_aux_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        temperature + dt * k3_temperature,
        pressure + dt * k3_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + dt, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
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
    temperature += c * (
        k1_temperature + 2.0 * k2_temperature + 2.0 * k3_temperature
        + k4_temperature)
    pressure += c * (
        k1_pressure + 2.0 * k2_pressure + 2.0 * k3_pressure + k4_pressure)
    fault_output0[:, :] = fo4[:, :]


# ---------------------------------------------------------------------------
# SAT asymmetric (central + paired dispatch via fd_type_code)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tp_rate_sat_asym_2d(
        D_l, D_r, dslip, dpsi,
        dtemperature, dpressure, fault_output,
        F_l, F_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    stage_params = friction_params.copy()
    for j in range(ny):
        effective = total_normal[j] - pressure[j, 0]
        if effective < 0.1:
            effective = 0.1
        stage_params[8, j] = -effective
    if fd_type_code == FD_CENTRAL_CODE:
        elastic_rate_asym_2d(
            D_l, D_r,
            F_l, F_r, slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t,
            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    else:
        elastic_rate_paired_asym_2d(
            D_l, D_r,
            F_l, F_r, slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t,
            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
    thermal_rates(
        dtemperature, dpressure, temperature, pressure,
        fault_output, psi, dpsi, stage_params, vw,
        gaussian, alpha_th, alpha_hy, pressurization, dz)


@njit(cache=True)
def rk4_step_sat_asym_tp_2d(
        F_l, F_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        fault_output0):
    """RK4 for asymmetric SAT elastodynamics, strong RS, temperature, and pressure."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_slip = np.empty_like(slip)
    k1_psi = np.empty_like(psi)
    k1_temperature = np.empty_like(temperature)
    k1_pressure = np.empty_like(pressure)
    fo1 = np.empty((ny, 6))
    _tp_rate_sat_asym_2d(
        k1_l, k1_r, k1_slip, k1_psi,
        k1_temperature, k1_pressure, fo1,
        F_l, F_r, slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_slip = np.empty_like(slip)
    k2_psi = np.empty_like(psi)
    k2_temperature = np.empty_like(temperature)
    k2_pressure = np.empty_like(pressure)
    fo2 = np.empty((ny, 6))
    _tp_rate_sat_asym_2d(
        k2_l, k2_r, k2_slip, k2_psi,
        k2_temperature, k2_pressure, fo2,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        temperature + 0.5 * dt * k1_temperature,
        pressure + 0.5 * dt * k1_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_slip = np.empty_like(slip)
    k3_psi = np.empty_like(psi)
    k3_temperature = np.empty_like(temperature)
    k3_pressure = np.empty_like(pressure)
    fo3 = np.empty((ny, 6))
    _tp_rate_sat_asym_2d(
        k3_l, k3_r, k3_slip, k3_psi,
        k3_temperature, k3_pressure, fo3,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        temperature + 0.5 * dt * k2_temperature,
        pressure + 0.5 * dt * k2_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_slip = np.empty_like(slip)
    k4_psi = np.empty_like(psi)
    k4_temperature = np.empty_like(temperature)
    k4_pressure = np.empty_like(pressure)
    fo4 = np.empty((ny, 6))
    _tp_rate_sat_asym_2d(
        k4_l, k4_r, k4_slip, k4_psi,
        k4_temperature, k4_pressure, fo4,
        F_l + dt * k3_l, F_r + dt * k3_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        temperature + dt * k3_temperature,
        pressure + dt * k3_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + dt, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
    temperature += c * (
        k1_temperature + 2.0 * k2_temperature + 2.0 * k3_temperature
        + k4_temperature)
    pressure += c * (
        k1_pressure + 2.0 * k2_pressure + 2.0 * k3_pressure + k4_pressure)
    fault_output0[:, :] = fo4[:, :]


# ---------------------------------------------------------------------------
# PML symmetric + Q (central + paired dispatch via fd_type_code)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tp_rate_q_pml_2d(
        D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r, dslip, dpsi,
        dtemperature, dpressure, fault_output,
        F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code):
    stage_params = friction_params.copy()
    for j in range(ny):
        effective = total_normal[j] - pressure[j, 0]
        if effective < 0.1:
            effective = 0.1
        stage_params[8, j] = -effective
    if fd_type_code == FD_CENTRAL_CODE:
        elastic_rate_pml_q_2d(
            D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
            F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
            slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            sigma_x_l, sigma_x_r, sigma_y,
            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)
    else:
        elastic_rate_paired_pml_q_2d(
            D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
            F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
            slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            sigma_x_l, sigma_x_r, sigma_y,
            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)
    thermal_rates(
        dtemperature, dpressure, temperature, pressure,
        fault_output, psi, dpsi, stage_params, vw,
        gaussian, alpha_th, alpha_hy, pressurization, dz)


@njit(cache=True)
def rk4_step_q_pml_tp_2d(
        F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, dt, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code,
        fault_output0):
    """RK4 for PML + Q elastodynamics, strong RS, temperature, and pressure."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_aux_l = np.empty_like(aux_l)
    k1_aux_r = np.empty_like(aux_r)
    k1_q_l = np.empty_like(q_l)
    k1_q_r = np.empty_like(q_r)
    k1_slip = np.empty_like(slip)
    k1_psi = np.empty_like(psi)
    k1_temperature = np.empty_like(temperature)
    k1_pressure = np.empty_like(pressure)
    fo1 = np.empty((ny, 6))
    _tp_rate_q_pml_2d(
        k1_l, k1_r, k1_aux_l, k1_aux_r, k1_q_l, k1_q_r, k1_slip, k1_psi,
        k1_temperature, k1_pressure, fo1,
        F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_aux_l = np.empty_like(aux_l)
    k2_aux_r = np.empty_like(aux_r)
    k2_q_l = np.empty_like(q_l)
    k2_q_r = np.empty_like(q_r)
    k2_slip = np.empty_like(slip)
    k2_psi = np.empty_like(psi)
    k2_temperature = np.empty_like(temperature)
    k2_pressure = np.empty_like(pressure)
    fo2 = np.empty((ny, 6))
    _tp_rate_q_pml_2d(
        k2_l, k2_r, k2_aux_l, k2_aux_r, k2_q_l, k2_q_r, k2_slip, k2_psi,
        k2_temperature, k2_pressure, fo2,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        aux_l + 0.5 * dt * k1_aux_l, aux_r + 0.5 * dt * k1_aux_r,
        q_l + 0.5 * dt * k1_q_l, q_r + 0.5 * dt * k1_q_r, q_id_l, q_id_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        temperature + 0.5 * dt * k1_temperature,
        pressure + 0.5 * dt * k1_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_aux_l = np.empty_like(aux_l)
    k3_aux_r = np.empty_like(aux_r)
    k3_q_l = np.empty_like(q_l)
    k3_q_r = np.empty_like(q_r)
    k3_slip = np.empty_like(slip)
    k3_psi = np.empty_like(psi)
    k3_temperature = np.empty_like(temperature)
    k3_pressure = np.empty_like(pressure)
    fo3 = np.empty((ny, 6))
    _tp_rate_q_pml_2d(
        k3_l, k3_r, k3_aux_l, k3_aux_r, k3_q_l, k3_q_r, k3_slip, k3_psi,
        k3_temperature, k3_pressure, fo3,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        aux_l + 0.5 * dt * k2_aux_l, aux_r + 0.5 * dt * k2_aux_r,
        q_l + 0.5 * dt * k2_q_l, q_r + 0.5 * dt * k2_q_r, q_id_l, q_id_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        temperature + 0.5 * dt * k2_temperature,
        pressure + 0.5 * dt * k2_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_aux_l = np.empty_like(aux_l)
    k4_aux_r = np.empty_like(aux_r)
    k4_q_l = np.empty_like(q_l)
    k4_q_r = np.empty_like(q_r)
    k4_slip = np.empty_like(slip)
    k4_psi = np.empty_like(psi)
    k4_temperature = np.empty_like(temperature)
    k4_pressure = np.empty_like(pressure)
    fo4 = np.empty((ny, 6))
    _tp_rate_q_pml_2d(
        k4_l, k4_r, k4_aux_l, k4_aux_r, k4_q_l, k4_q_r, k4_slip, k4_psi,
        k4_temperature, k4_pressure, fo4,
        F_l + dt * k3_l, F_r + dt * k3_r,
        aux_l + dt * k3_aux_l, aux_r + dt * k3_aux_r,
        q_l + dt * k3_q_l, q_r + dt * k3_q_r, q_id_l, q_id_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        temperature + dt * k3_temperature,
        pressure + dt * k3_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    c = dt / 6.0
    F_l += c * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
    F_r += c * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    aux_l += c * (k1_aux_l + 2.0 * k2_aux_l + 2.0 * k3_aux_l + k4_aux_l)
    aux_r += c * (k1_aux_r + 2.0 * k2_aux_r + 2.0 * k3_aux_r + k4_aux_r)
    q_l += c * (k1_q_l + 2.0 * k2_q_l + 2.0 * k3_q_l + k4_q_l)
    q_r += c * (k1_q_r + 2.0 * k2_q_r + 2.0 * k3_q_r + k4_q_r)
    slip += c * (k1_slip + 2.0 * k2_slip + 2.0 * k3_slip + k4_slip)
    psi += c * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
    temperature += c * (
        k1_temperature + 2.0 * k2_temperature + 2.0 * k3_temperature
        + k4_temperature)
    pressure += c * (
        k1_pressure + 2.0 * k2_pressure + 2.0 * k3_pressure + k4_pressure)
    fault_output0[:, :] = fo4[:, :]


# ---------------------------------------------------------------------------
# SAT symmetric + Q (central + paired dispatch via fd_type_code)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tp_rate_q_sat_2d(
        D_l, D_r, q_rate_l, q_rate_r, dslip, dpsi,
        dtemperature, dpressure, fault_output,
        F_l, F_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code):
    stage_params = friction_params.copy()
    for j in range(ny):
        effective = total_normal[j] - pressure[j, 0]
        if effective < 0.1:
            effective = 0.1
        stage_params[8, j] = -effective
    if fd_type_code == FD_CENTRAL_CODE:
        elastic_rate_q_2d(
            D_l, D_r, q_rate_l, q_rate_r,
            F_l, F_r, q_l, q_r, q_id_l, q_id_r,
            slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)
    else:
        elastic_rate_paired_q_2d(
            D_l, D_r, q_rate_l, q_rate_r,
            F_l, F_r, q_l, q_r, q_id_l, q_id_r,
            slip, psi, dslip, dpsi, fault_output,
            stage_params, Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
            fd_type_code, sbp_family_code, r_l, r_r,
            rho, twomulam, mu, mode, fric_flag, nuc_flag,
            rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
            source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)
    thermal_rates(
        dtemperature, dpressure, temperature, pressure,
        fault_output, psi, dpsi, stage_params, vw,
        gaussian, alpha_th, alpha_hy, pressurization, dz)


@njit(cache=True)
def rk4_step_q_sat_tp_2d(
        F_l, F_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, dt, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code,
        fault_output0):
    """RK4 for SAT + Q elastodynamics, strong RS, temperature, and pressure."""
    k1_l = np.empty_like(F_l)
    k1_r = np.empty_like(F_r)
    k1_q_l = np.empty_like(q_l)
    k1_q_r = np.empty_like(q_r)
    k1_slip = np.empty_like(slip)
    k1_psi = np.empty_like(psi)
    k1_temperature = np.empty_like(temperature)
    k1_pressure = np.empty_like(pressure)
    fo1 = np.empty((ny, 6))
    _tp_rate_q_sat_2d(
        k1_l, k1_r, k1_q_l, k1_q_r, k1_slip, k1_psi,
        k1_temperature, k1_pressure, fo1,
        F_l, F_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, temperature, pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    k2_l = np.empty_like(F_l)
    k2_r = np.empty_like(F_r)
    k2_q_l = np.empty_like(q_l)
    k2_q_r = np.empty_like(q_r)
    k2_slip = np.empty_like(slip)
    k2_psi = np.empty_like(psi)
    k2_temperature = np.empty_like(temperature)
    k2_pressure = np.empty_like(pressure)
    fo2 = np.empty((ny, 6))
    _tp_rate_q_sat_2d(
        k2_l, k2_r, k2_q_l, k2_q_r, k2_slip, k2_psi,
        k2_temperature, k2_pressure, fo2,
        F_l + 0.5 * dt * k1_l, F_r + 0.5 * dt * k1_r,
        q_l + 0.5 * dt * k1_q_l, q_r + 0.5 * dt * k1_q_r, q_id_l, q_id_r,
        slip + 0.5 * dt * k1_slip, psi + 0.5 * dt * k1_psi,
        temperature + 0.5 * dt * k1_temperature,
        pressure + 0.5 * dt * k1_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    k3_l = np.empty_like(F_l)
    k3_r = np.empty_like(F_r)
    k3_q_l = np.empty_like(q_l)
    k3_q_r = np.empty_like(q_r)
    k3_slip = np.empty_like(slip)
    k3_psi = np.empty_like(psi)
    k3_temperature = np.empty_like(temperature)
    k3_pressure = np.empty_like(pressure)
    fo3 = np.empty((ny, 6))
    _tp_rate_q_sat_2d(
        k3_l, k3_r, k3_q_l, k3_q_r, k3_slip, k3_psi,
        k3_temperature, k3_pressure, fo3,
        F_l + 0.5 * dt * k2_l, F_r + 0.5 * dt * k2_r,
        q_l + 0.5 * dt * k2_q_l, q_r + 0.5 * dt * k2_q_r, q_id_l, q_id_r,
        slip + 0.5 * dt * k2_slip, psi + 0.5 * dt * k2_psi,
        temperature + 0.5 * dt * k2_temperature,
        pressure + 0.5 * dt * k2_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + 0.5 * dt, nx, ny, nf, dx, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code)

    k4_l = np.empty_like(F_l)
    k4_r = np.empty_like(F_r)
    k4_q_l = np.empty_like(q_l)
    k4_q_r = np.empty_like(q_r)
    k4_slip = np.empty_like(slip)
    k4_psi = np.empty_like(psi)
    k4_temperature = np.empty_like(temperature)
    k4_pressure = np.empty_like(pressure)
    fo4 = np.empty((ny, 6))
    _tp_rate_q_sat_2d(
        k4_l, k4_r, k4_q_l, k4_q_r, k4_slip, k4_psi,
        k4_temperature, k4_pressure, fo4,
        F_l + dt * k3_l, F_r + dt * k3_r,
        q_l + dt * k3_q_l, q_r + dt * k3_q_r, q_id_l, q_id_r,
        slip + dt * k3_slip, psi + dt * k3_psi,
        temperature + dt * k3_temperature,
        pressure + dt * k3_pressure,
        friction_params, total_normal, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz,
        Y_arr, Y0, t + dt, nx, ny, nf, dx, dy, order,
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
    temperature += c * (
        k1_temperature + 2.0 * k2_temperature + 2.0 * k3_temperature
        + k4_temperature)
    pressure += c * (
        k1_pressure + 2.0 * k2_pressure + 2.0 * k3_pressure + k4_pressure)
    fault_output0[:, :] = fo4[:, :]


# ---------------------------------------------------------------------------
# Fault diagnostics
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def thermal_fault_diagnostics(
        output, temperature, pressure, total_normal, fault_output):
    """Fill T, p, effective stress, and frictional heat-rate diagnostics."""
    ny = temperature.shape[0]
    for j in prange(ny):
        output[j, 0] = temperature[j, 0]
        output[j, 1] = pressure[j, 0]
        effective = -fault_output[j, 2]
        output[j, 2] = effective if effective > 0.0 else 0.0
        output[j, 3] = math.fabs(fault_output[j, 3] * fault_output[j, 1])
