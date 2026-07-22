"""Elastic rate kernels."""

import math

import numpy as np
from numba import njit, prange

from .boundary import _bc_x_left, _bc_x_right, _bc_y_bottom, _bc_y_top
from .fd_dispatch import (
    boundary_weight_2d,
    derivative_x_2d,
    derivative_x_minus_2d,
    derivative_x_plus_2d,
    derivative_y_2d,
    derivative_y_minus_2d,
    derivative_y_plus_2d,
)
from .interface import (
    _interface_kernel_2d,
    _interface_kernel_asym_2d,
    _interface_kernel_ncf_2d,
)
from .source import _inject_source_2d, _inject_source_interface_2d


@njit(parallel=True, cache=True)
def _apply_q_memory_mode_ii(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                            q_id_l, q_id_r, tau_p, weight_p, tau_s, weight_s,
                            nx, ny, n_mech, q_storage_code):
    """Update Mode II stress-memory variables and attenuate stress rates."""
    coarse_grained = q_storage_code == 1
    for i in prange(nx):
        for j in range(ny):
            sxx_l = D_l[i, j, 2]
            syy_l = D_l[i, j, 3]
            sxy_l = D_l[i, j, 4]
            sxx_r = D_r[i, j, 2]
            syy_r = D_r[i, j, 3]
            sxy_r = D_r[i, j, 4]
            mem_sxx_l = 0.0
            mem_syy_l = 0.0
            mem_sxy_l = 0.0
            mem_sxx_r = 0.0
            mem_syy_r = 0.0
            mem_sxy_r = 0.0

            if coarse_grained:
                ml = q_id_l[i, j]
                mr = q_id_r[i, j]
                inv_tau_p_l = 1.0 / tau_p[ml]
                inv_tau_s_l = 1.0 / tau_s[ml]
                inv_tau_p_r = 1.0 / tau_p[mr]
                inv_tau_s_r = 1.0 / tau_s[mr]
                scale = float(n_mech)

                q_rate_l[i, j, 0, 0] = (
                    scale * weight_p[ml] * sxx_l - q_l[i, j, 0, 0]) * inv_tau_p_l
                q_rate_l[i, j, 0, 1] = (
                    scale * weight_p[ml] * syy_l - q_l[i, j, 0, 1]) * inv_tau_p_l
                q_rate_l[i, j, 0, 2] = (
                    scale * weight_s[ml] * sxy_l - q_l[i, j, 0, 2]) * inv_tau_s_l

                q_rate_r[i, j, 0, 0] = (
                    scale * weight_p[mr] * sxx_r - q_r[i, j, 0, 0]) * inv_tau_p_r
                q_rate_r[i, j, 0, 1] = (
                    scale * weight_p[mr] * syy_r - q_r[i, j, 0, 1]) * inv_tau_p_r
                q_rate_r[i, j, 0, 2] = (
                    scale * weight_s[mr] * sxy_r - q_r[i, j, 0, 2]) * inv_tau_s_r

                mem_sxx_l = q_l[i, j, 0, 0]
                mem_syy_l = q_l[i, j, 0, 1]
                mem_sxy_l = q_l[i, j, 0, 2]
                mem_sxx_r = q_r[i, j, 0, 0]
                mem_syy_r = q_r[i, j, 0, 1]
                mem_sxy_r = q_r[i, j, 0, 2]
            else:
                for m in range(n_mech):
                    inv_tau_p = 1.0 / tau_p[m]
                    inv_tau_s = 1.0 / tau_s[m]

                    q_rate_l[i, j, m, 0] = (weight_p[m] * sxx_l - q_l[i, j, m, 0]) * inv_tau_p
                    q_rate_l[i, j, m, 1] = (weight_p[m] * syy_l - q_l[i, j, m, 1]) * inv_tau_p
                    q_rate_l[i, j, m, 2] = (weight_s[m] * sxy_l - q_l[i, j, m, 2]) * inv_tau_s

                    q_rate_r[i, j, m, 0] = (weight_p[m] * sxx_r - q_r[i, j, m, 0]) * inv_tau_p
                    q_rate_r[i, j, m, 1] = (weight_p[m] * syy_r - q_r[i, j, m, 1]) * inv_tau_p
                    q_rate_r[i, j, m, 2] = (weight_s[m] * sxy_r - q_r[i, j, m, 2]) * inv_tau_s

                    mem_sxx_l += q_l[i, j, m, 0]
                    mem_syy_l += q_l[i, j, m, 1]
                    mem_sxy_l += q_l[i, j, m, 2]
                    mem_sxx_r += q_r[i, j, m, 0]
                    mem_syy_r += q_r[i, j, m, 1]
                    mem_sxy_r += q_r[i, j, m, 2]

            D_l[i, j, 2] = sxx_l - mem_sxx_l
            D_l[i, j, 3] = syy_l - mem_syy_l
            D_l[i, j, 4] = sxy_l - mem_sxy_l
            D_r[i, j, 2] = sxx_r - mem_sxx_r
            D_r[i, j, 3] = syy_r - mem_syy_r
            D_r[i, j, 4] = sxy_r - mem_sxy_r


@njit(parallel=True, cache=True)
def _apply_q_memory_side_mode_ii(D, q, q_rate, q_id,
                                 tau_p, weight_p, tau_s, weight_s,
                                 nx, ny, n_mech, q_storage_code):
    """Update Mode II Q memory for one independently sized domain block."""
    coarse_grained = q_storage_code == 1
    for i in prange(nx):
        for j in range(ny):
            stress_xx = D[i, j, 2]
            stress_yy = D[i, j, 3]
            stress_xy = D[i, j, 4]
            memory_xx = 0.0
            memory_yy = 0.0
            memory_xy = 0.0
            if coarse_grained:
                mechanism = q_id[i, j]
                scale = float(n_mech)
                q_rate[i, j, 0, 0] = (
                    scale * weight_p[mechanism] * stress_xx - q[i, j, 0, 0]
                ) / tau_p[mechanism]
                q_rate[i, j, 0, 1] = (
                    scale * weight_p[mechanism] * stress_yy - q[i, j, 0, 1]
                ) / tau_p[mechanism]
                q_rate[i, j, 0, 2] = (
                    scale * weight_s[mechanism] * stress_xy - q[i, j, 0, 2]
                ) / tau_s[mechanism]
                memory_xx = q[i, j, 0, 0]
                memory_yy = q[i, j, 0, 1]
                memory_xy = q[i, j, 0, 2]
            else:
                for mechanism in range(n_mech):
                    q_rate[i, j, mechanism, 0] = (
                        weight_p[mechanism] * stress_xx - q[i, j, mechanism, 0]
                    ) / tau_p[mechanism]
                    q_rate[i, j, mechanism, 1] = (
                        weight_p[mechanism] * stress_yy - q[i, j, mechanism, 1]
                    ) / tau_p[mechanism]
                    q_rate[i, j, mechanism, 2] = (
                        weight_s[mechanism] * stress_xy - q[i, j, mechanism, 2]
                    ) / tau_s[mechanism]
                    memory_xx += q[i, j, mechanism, 0]
                    memory_yy += q[i, j, mechanism, 1]
                    memory_xy += q[i, j, mechanism, 2]
            D[i, j, 2] = stress_xx - memory_xx
            D[i, j, 3] = stress_yy - memory_yy
            D[i, j, 4] = stress_xy - memory_xy


@njit(parallel=True, cache=True)
def _apply_q_memory_side_mode_iii(D, q, q_rate, q_id,
                                  tau_s, weight_s,
                                  nx, ny, n_mech, q_storage_code):
    """Update Mode III Q memory (sxz, syz) for one domain block."""
    coarse_grained = q_storage_code == 1
    for i in prange(nx):
        for j in range(ny):
            sxz = D[i, j, 1]
            syz = D[i, j, 2]
            mem_sxz = 0.0
            mem_syz = 0.0
            if coarse_grained:
                m = q_id[i, j]
                scale = float(n_mech)
                q_rate[i, j, 0, 0] = (scale * weight_s[m] * sxz - q[i, j, 0, 0]) / tau_s[m]
                q_rate[i, j, 0, 1] = (scale * weight_s[m] * syz - q[i, j, 0, 1]) / tau_s[m]
                mem_sxz = q[i, j, 0, 0]
                mem_syz = q[i, j, 0, 1]
            else:
                for m in range(n_mech):
                    q_rate[i, j, m, 0] = (weight_s[m] * sxz - q[i, j, m, 0]) / tau_s[m]
                    q_rate[i, j, m, 1] = (weight_s[m] * syz - q[i, j, m, 1]) / tau_s[m]
                    mem_sxz += q[i, j, m, 0]
                    mem_syz += q[i, j, m, 1]
            D[i, j, 1] = sxz - mem_sxz
            D[i, j, 2] = syz - mem_syz


@njit(parallel=True, cache=True)
def _apply_q_memory_mode_iii(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                              q_id_l, q_id_r, tau_s, weight_s,
                              nx, ny, n_mech, q_storage_code):
    """Update symmetric-grid Mode III Q memory for both domain blocks."""
    coarse_grained = q_storage_code == 1
    for i in prange(nx):
        for j in range(ny):
            sxz_l = D_l[i, j, 1]
            syz_l = D_l[i, j, 2]
            sxz_r = D_r[i, j, 1]
            syz_r = D_r[i, j, 2]
            mem_sxz_l = 0.0
            mem_syz_l = 0.0
            mem_sxz_r = 0.0
            mem_syz_r = 0.0
            if coarse_grained:
                ml = q_id_l[i, j]
                mr = q_id_r[i, j]
                scale = float(n_mech)
                q_rate_l[i, j, 0, 0] = (
                    scale * weight_s[ml] * sxz_l - q_l[i, j, 0, 0]) / tau_s[ml]
                q_rate_l[i, j, 0, 1] = (
                    scale * weight_s[ml] * syz_l - q_l[i, j, 0, 1]) / tau_s[ml]
                q_rate_r[i, j, 0, 0] = (
                    scale * weight_s[mr] * sxz_r - q_r[i, j, 0, 0]) / tau_s[mr]
                q_rate_r[i, j, 0, 1] = (
                    scale * weight_s[mr] * syz_r - q_r[i, j, 0, 1]) / tau_s[mr]
                mem_sxz_l = q_l[i, j, 0, 0]
                mem_syz_l = q_l[i, j, 0, 1]
                mem_sxz_r = q_r[i, j, 0, 0]
                mem_syz_r = q_r[i, j, 0, 1]
            else:
                for m in range(n_mech):
                    q_rate_l[i, j, m, 0] = (
                        weight_s[m] * sxz_l - q_l[i, j, m, 0]) / tau_s[m]
                    q_rate_l[i, j, m, 1] = (
                        weight_s[m] * syz_l - q_l[i, j, m, 1]) / tau_s[m]
                    q_rate_r[i, j, m, 0] = (
                        weight_s[m] * sxz_r - q_r[i, j, m, 0]) / tau_s[m]
                    q_rate_r[i, j, m, 1] = (
                        weight_s[m] * syz_r - q_r[i, j, m, 1]) / tau_s[m]
                    mem_sxz_l += q_l[i, j, m, 0]
                    mem_syz_l += q_l[i, j, m, 1]
                    mem_sxz_r += q_r[i, j, m, 0]
                    mem_syz_r += q_r[i, j, m, 1]
            D_l[i, j, 1] = sxz_l - mem_sxz_l
            D_l[i, j, 2] = syz_l - mem_syz_l
            D_r[i, j, 1] = sxz_r - mem_sxz_r
            D_r[i, j, 2] = syz_r - mem_syz_r


@njit(cache=True)
def _apply_q_memory_side(D, q, q_rate, q_id, tau_p, weight_p, tau_s, weight_s,
                          nx, ny, n_mech, q_storage_code, mode):
    """Mode-aware Q memory dispatch for one domain block."""
    if mode == 2:
        _apply_q_memory_side_mode_ii(D, q, q_rate, q_id, tau_p, weight_p, tau_s, weight_s,
                                     nx, ny, n_mech, q_storage_code)
    else:
        _apply_q_memory_side_mode_iii(D, q, q_rate, q_id, tau_s, weight_s,
                                      nx, ny, n_mech, q_storage_code)


@njit(cache=True)
def _apply_q_memory(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                    q_id_l, q_id_r, tau_p, weight_p, tau_s, weight_s,
                    nx, ny, n_mech, q_storage_code, mode):
    """Mode-aware Q memory dispatch for symmetric (equal-size) left/right blocks."""
    if mode == 2:
        _apply_q_memory_mode_ii(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                                q_id_l, q_id_r, tau_p, weight_p, tau_s, weight_s,
                                nx, ny, n_mech, q_storage_code)
    else:
        _apply_q_memory_mode_iii(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                                 q_id_l, q_id_r, tau_s, weight_s,
                                 nx, ny, n_mech, q_storage_code)


@njit(parallel=True, cache=True)
def _apply_pml_aux_2d(DxF, DyF, aux, aux_rate, sigma_x, sigma_y, nx, ny, nf):
    """Update unsplit PML auxiliary rates and add auxiliaries to derivatives."""
    for i in prange(nx):
        sx = sigma_x[i]
        for j in range(ny):
            sy = sigma_y[j]
            for k in range(nf):
                dx = DxF[i, j, k]
                dy = DyF[i, j, k]
                ax = aux[i, j, k]
                ay = aux[i, j, nf + k]
                aux_rate[i, j, k] = -sx * (ax + dx)
                aux_rate[i, j, nf + k] = -sy * (ay + dy)
                DxF[i, j, k] = dx + ax
                DyF[i, j, k] = dy + ay


@njit(parallel=True, cache=True)
def _apply_pml_aux_paired_2d(Dpx, Dmx, Dpy, Dmy,
                              aux, aux_rate, sigma_x, sigma_y, nx, ny, nf):
    """Apply unsplit PML auxiliaries to paired upwind central derivative parts."""
    for i in prange(nx):
        sx = sigma_x[i]
        for j in range(ny):
            sy = sigma_y[j]
            for k in range(nf):
                cx = 0.5 * (Dpx[i, j, k] + Dmx[i, j, k])
                qx = 0.5 * (Dpx[i, j, k] - Dmx[i, j, k])
                cy = 0.5 * (Dpy[i, j, k] + Dmy[i, j, k])
                qy = 0.5 * (Dpy[i, j, k] - Dmy[i, j, k])
                ax = aux[i, j, k]
                ay = aux[i, j, nf + k]

                aux_rate[i, j, k] = -sx * (ax + cx)
                aux_rate[i, j, nf + k] = -sy * (ay + cy)

                cx_eff = cx + ax
                cy_eff = cy + ay
                Dpx[i, j, k] = cx_eff + qx
                Dmx[i, j, k] = cx_eff - qx
                Dpy[i, j, k] = cy_eff + qy
                Dmy[i, j, k] = cy_eff - qy


@njit(parallel=True, cache=True)
def _assemble_rates_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                        rho, twomulam, mu, nx, ny, mode):
    """
    Assemble elastic rate equations from x/y derivatives.

    Mode II uses fields [vx, vy, sxx, syy, sxy]. Mode III uses
    [vz, sxz, syz].
    """
    inv_rho = 1.0 / rho
    lam = twomulam - 2.0 * mu

    if mode == 2:
        for i in prange(nx):
            for j in range(ny):
                D_l[i, j, 0] = inv_rho * (DxF_l[i, j, 2] + DyF_l[i, j, 4])
                D_l[i, j, 1] = inv_rho * (DxF_l[i, j, 4] + DyF_l[i, j, 3])
                D_l[i, j, 2] = twomulam * DxF_l[i, j, 0] + lam * DyF_l[i, j, 1]
                D_l[i, j, 3] = twomulam * DyF_l[i, j, 1] + lam * DxF_l[i, j, 0]
                D_l[i, j, 4] = mu * (DyF_l[i, j, 0] + DxF_l[i, j, 1])

                D_r[i, j, 0] = inv_rho * (DxF_r[i, j, 2] + DyF_r[i, j, 4])
                D_r[i, j, 1] = inv_rho * (DxF_r[i, j, 4] + DyF_r[i, j, 3])
                D_r[i, j, 2] = twomulam * DxF_r[i, j, 0] + lam * DyF_r[i, j, 1]
                D_r[i, j, 3] = twomulam * DyF_r[i, j, 1] + lam * DxF_r[i, j, 0]
                D_r[i, j, 4] = mu * (DyF_r[i, j, 0] + DxF_r[i, j, 1])

    else:
        for i in prange(nx):
            for j in range(ny):
                D_l[i, j, 0] = inv_rho * (DxF_l[i, j, 1] + DyF_l[i, j, 2])
                D_l[i, j, 1] = mu * DxF_l[i, j, 0]
                D_l[i, j, 2] = mu * DyF_l[i, j, 0]

                D_r[i, j, 0] = inv_rho * (DxF_r[i, j, 1] + DyF_r[i, j, 2])
                D_r[i, j, 1] = mu * DxF_r[i, j, 0]
                D_r[i, j, 2] = mu * DyF_r[i, j, 0]


@njit(parallel=True, cache=True)
def _assemble_rates_upwind_2d(D_l, D_r,
                               Dpx_l, Dmx_l, Dpy_l, Dmy_l,
                               Dpx_r, Dmx_r, Dpy_r, Dmy_r,
                               rho, twomulam, mu, nx, ny, mode):
    """
    Assemble elastic rates using paired upwind SBP derivatives.

    The split is A * (D+ + D-) / 2 + |A| * (D+ - D-) / 2 in each direction.
    Since H(D+ - D-) is negative semidefinite, the |A| term adds controlled
    upwind dissipation while preserving the central consistency term.
    """
    inv_rho = 1.0 / rho
    lam = twomulam - 2.0 * mu
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    lam_over_zp = lam / zp

    if mode == 2:
        for i in prange(nx):
            for j in range(ny):
                vx_x_l = 0.5 * (Dpx_l[i, j, 0] + Dmx_l[i, j, 0])
                vy_x_l = 0.5 * (Dpx_l[i, j, 1] + Dmx_l[i, j, 1])
                sxx_x_l = 0.5 * (Dpx_l[i, j, 2] + Dmx_l[i, j, 2])
                sxy_x_l = 0.5 * (Dpx_l[i, j, 4] + Dmx_l[i, j, 4])
                vx_y_l = 0.5 * (Dpy_l[i, j, 0] + Dmy_l[i, j, 0])
                vy_y_l = 0.5 * (Dpy_l[i, j, 1] + Dmy_l[i, j, 1])
                syy_y_l = 0.5 * (Dpy_l[i, j, 3] + Dmy_l[i, j, 3])
                sxy_y_l = 0.5 * (Dpy_l[i, j, 4] + Dmy_l[i, j, 4])

                vx_dx_l = 0.5 * (Dpx_l[i, j, 0] - Dmx_l[i, j, 0])
                vy_dx_l = 0.5 * (Dpx_l[i, j, 1] - Dmx_l[i, j, 1])
                sxx_dx_l = 0.5 * (Dpx_l[i, j, 2] - Dmx_l[i, j, 2])
                sxy_dx_l = 0.5 * (Dpx_l[i, j, 4] - Dmx_l[i, j, 4])
                vx_dy_l = 0.5 * (Dpy_l[i, j, 0] - Dmy_l[i, j, 0])
                vy_dy_l = 0.5 * (Dpy_l[i, j, 1] - Dmy_l[i, j, 1])
                syy_dy_l = 0.5 * (Dpy_l[i, j, 3] - Dmy_l[i, j, 3])
                sxy_dy_l = 0.5 * (Dpy_l[i, j, 4] - Dmy_l[i, j, 4])

                D_l[i, j, 0] = (
                    inv_rho * (sxx_x_l + sxy_y_l)
                    + cp * vx_dx_l + cs * vx_dy_l
                )
                D_l[i, j, 1] = (
                    inv_rho * (sxy_x_l + syy_y_l)
                    + cs * vy_dx_l + cp * vy_dy_l
                )
                D_l[i, j, 2] = (
                    twomulam * vx_x_l + lam * vy_y_l
                    + cp * sxx_dx_l + lam_over_zp * syy_dy_l
                )
                D_l[i, j, 3] = (
                    twomulam * vy_y_l + lam * vx_x_l
                    + lam_over_zp * sxx_dx_l + cp * syy_dy_l
                )
                D_l[i, j, 4] = (
                    mu * (vy_x_l + vx_y_l)
                    + cs * sxy_dx_l + cs * sxy_dy_l
                )

                vx_x_r = 0.5 * (Dpx_r[i, j, 0] + Dmx_r[i, j, 0])
                vy_x_r = 0.5 * (Dpx_r[i, j, 1] + Dmx_r[i, j, 1])
                sxx_x_r = 0.5 * (Dpx_r[i, j, 2] + Dmx_r[i, j, 2])
                sxy_x_r = 0.5 * (Dpx_r[i, j, 4] + Dmx_r[i, j, 4])
                vx_y_r = 0.5 * (Dpy_r[i, j, 0] + Dmy_r[i, j, 0])
                vy_y_r = 0.5 * (Dpy_r[i, j, 1] + Dmy_r[i, j, 1])
                syy_y_r = 0.5 * (Dpy_r[i, j, 3] + Dmy_r[i, j, 3])
                sxy_y_r = 0.5 * (Dpy_r[i, j, 4] + Dmy_r[i, j, 4])

                vx_dx_r = 0.5 * (Dpx_r[i, j, 0] - Dmx_r[i, j, 0])
                vy_dx_r = 0.5 * (Dpx_r[i, j, 1] - Dmx_r[i, j, 1])
                sxx_dx_r = 0.5 * (Dpx_r[i, j, 2] - Dmx_r[i, j, 2])
                sxy_dx_r = 0.5 * (Dpx_r[i, j, 4] - Dmx_r[i, j, 4])
                vx_dy_r = 0.5 * (Dpy_r[i, j, 0] - Dmy_r[i, j, 0])
                vy_dy_r = 0.5 * (Dpy_r[i, j, 1] - Dmy_r[i, j, 1])
                syy_dy_r = 0.5 * (Dpy_r[i, j, 3] - Dmy_r[i, j, 3])
                sxy_dy_r = 0.5 * (Dpy_r[i, j, 4] - Dmy_r[i, j, 4])

                D_r[i, j, 0] = (
                    inv_rho * (sxx_x_r + sxy_y_r)
                    + cp * vx_dx_r + cs * vx_dy_r
                )
                D_r[i, j, 1] = (
                    inv_rho * (sxy_x_r + syy_y_r)
                    + cs * vy_dx_r + cp * vy_dy_r
                )
                D_r[i, j, 2] = (
                    twomulam * vx_x_r + lam * vy_y_r
                    + cp * sxx_dx_r + lam_over_zp * syy_dy_r
                )
                D_r[i, j, 3] = (
                    twomulam * vy_y_r + lam * vx_x_r
                    + lam_over_zp * sxx_dx_r + cp * syy_dy_r
                )
                D_r[i, j, 4] = (
                    mu * (vy_x_r + vx_y_r)
                    + cs * sxy_dx_r + cs * sxy_dy_r
                )

    else:
        for i in prange(nx):
            for j in range(ny):
                vz_x_l = 0.5 * (Dpx_l[i, j, 0] + Dmx_l[i, j, 0])
                sxz_x_l = 0.5 * (Dpx_l[i, j, 1] + Dmx_l[i, j, 1])
                syz_y_l = 0.5 * (Dpy_l[i, j, 2] + Dmy_l[i, j, 2])
                vz_y_l = 0.5 * (Dpy_l[i, j, 0] + Dmy_l[i, j, 0])
                vz_dx_l = 0.5 * (Dpx_l[i, j, 0] - Dmx_l[i, j, 0])
                sxz_dx_l = 0.5 * (Dpx_l[i, j, 1] - Dmx_l[i, j, 1])
                vz_dy_l = 0.5 * (Dpy_l[i, j, 0] - Dmy_l[i, j, 0])
                syz_dy_l = 0.5 * (Dpy_l[i, j, 2] - Dmy_l[i, j, 2])

                D_l[i, j, 0] = inv_rho * (sxz_x_l + syz_y_l) + cs * (vz_dx_l + vz_dy_l)
                D_l[i, j, 1] = mu * vz_x_l + cs * sxz_dx_l
                D_l[i, j, 2] = mu * vz_y_l + cs * syz_dy_l

                vz_x_r = 0.5 * (Dpx_r[i, j, 0] + Dmx_r[i, j, 0])
                sxz_x_r = 0.5 * (Dpx_r[i, j, 1] + Dmx_r[i, j, 1])
                syz_y_r = 0.5 * (Dpy_r[i, j, 2] + Dmy_r[i, j, 2])
                vz_y_r = 0.5 * (Dpy_r[i, j, 0] + Dmy_r[i, j, 0])
                vz_dx_r = 0.5 * (Dpx_r[i, j, 0] - Dmx_r[i, j, 0])
                sxz_dx_r = 0.5 * (Dpx_r[i, j, 1] - Dmx_r[i, j, 1])
                vz_dy_r = 0.5 * (Dpy_r[i, j, 0] - Dmy_r[i, j, 0])
                syz_dy_r = 0.5 * (Dpy_r[i, j, 2] - Dmy_r[i, j, 2])

                D_r[i, j, 0] = inv_rho * (sxz_x_r + syz_y_r) + cs * (vz_dx_r + vz_dy_r)
                D_r[i, j, 1] = mu * vz_x_r + cs * sxz_dx_r
                D_r[i, j, 2] = mu * vz_y_r + cs * syz_dy_r


@njit(parallel=True, cache=True)
def _assemble_rates_asym_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                             rho, twomulam, mu, nx_l, nx_r, ny, mode):
    """Assemble central elastic rates for unequal left/right x grids."""
    inv_rho = 1.0 / rho
    lam = twomulam - 2.0 * mu

    if mode == 2:
        for i in prange(nx_l):
            for j in range(ny):
                D_l[i, j, 0] = inv_rho * (DxF_l[i, j, 2] + DyF_l[i, j, 4])
                D_l[i, j, 1] = inv_rho * (DxF_l[i, j, 4] + DyF_l[i, j, 3])
                D_l[i, j, 2] = twomulam * DxF_l[i, j, 0] + lam * DyF_l[i, j, 1]
                D_l[i, j, 3] = twomulam * DyF_l[i, j, 1] + lam * DxF_l[i, j, 0]
                D_l[i, j, 4] = mu * (DyF_l[i, j, 0] + DxF_l[i, j, 1])

        for i in prange(nx_r):
            for j in range(ny):
                D_r[i, j, 0] = inv_rho * (DxF_r[i, j, 2] + DyF_r[i, j, 4])
                D_r[i, j, 1] = inv_rho * (DxF_r[i, j, 4] + DyF_r[i, j, 3])
                D_r[i, j, 2] = twomulam * DxF_r[i, j, 0] + lam * DyF_r[i, j, 1]
                D_r[i, j, 3] = twomulam * DyF_r[i, j, 1] + lam * DxF_r[i, j, 0]
                D_r[i, j, 4] = mu * (DyF_r[i, j, 0] + DxF_r[i, j, 1])
    else:
        for i in prange(nx_l):
            for j in range(ny):
                D_l[i, j, 0] = inv_rho * (DxF_l[i, j, 1] + DyF_l[i, j, 2])
                D_l[i, j, 1] = mu * DxF_l[i, j, 0]
                D_l[i, j, 2] = mu * DyF_l[i, j, 0]

        for i in prange(nx_r):
            for j in range(ny):
                D_r[i, j, 0] = inv_rho * (DxF_r[i, j, 1] + DyF_r[i, j, 2])
                D_r[i, j, 1] = mu * DxF_r[i, j, 0]
                D_r[i, j, 2] = mu * DyF_r[i, j, 0]


@njit(parallel=True, cache=True)
def _assemble_rates_upwind_asym_2d(D_l, D_r,
                                    Dpx_l, Dmx_l, Dpy_l, Dmy_l,
                                    Dpx_r, Dmx_r, Dpy_r, Dmy_r,
                                    rho, twomulam, mu, nx_l, nx_r, ny, mode):
    """Assemble paired upwind/DRP rates for unequal left/right x grids."""
    inv_rho = 1.0 / rho
    lam = twomulam - 2.0 * mu
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    lam_over_zp = lam / zp

    if mode == 2:
        for i in prange(nx_l):
            for j in range(ny):
                vx_x = 0.5 * (Dpx_l[i, j, 0] + Dmx_l[i, j, 0])
                vy_x = 0.5 * (Dpx_l[i, j, 1] + Dmx_l[i, j, 1])
                sxx_x = 0.5 * (Dpx_l[i, j, 2] + Dmx_l[i, j, 2])
                sxy_x = 0.5 * (Dpx_l[i, j, 4] + Dmx_l[i, j, 4])
                vx_y = 0.5 * (Dpy_l[i, j, 0] + Dmy_l[i, j, 0])
                vy_y = 0.5 * (Dpy_l[i, j, 1] + Dmy_l[i, j, 1])
                syy_y = 0.5 * (Dpy_l[i, j, 3] + Dmy_l[i, j, 3])
                sxy_y = 0.5 * (Dpy_l[i, j, 4] + Dmy_l[i, j, 4])
                vx_dx = 0.5 * (Dpx_l[i, j, 0] - Dmx_l[i, j, 0])
                vy_dx = 0.5 * (Dpx_l[i, j, 1] - Dmx_l[i, j, 1])
                sxx_dx = 0.5 * (Dpx_l[i, j, 2] - Dmx_l[i, j, 2])
                sxy_dx = 0.5 * (Dpx_l[i, j, 4] - Dmx_l[i, j, 4])
                vx_dy = 0.5 * (Dpy_l[i, j, 0] - Dmy_l[i, j, 0])
                vy_dy = 0.5 * (Dpy_l[i, j, 1] - Dmy_l[i, j, 1])
                syy_dy = 0.5 * (Dpy_l[i, j, 3] - Dmy_l[i, j, 3])
                sxy_dy = 0.5 * (Dpy_l[i, j, 4] - Dmy_l[i, j, 4])
                D_l[i, j, 0] = inv_rho * (sxx_x + sxy_y) + cp * vx_dx + cs * vx_dy
                D_l[i, j, 1] = inv_rho * (sxy_x + syy_y) + cs * vy_dx + cp * vy_dy
                D_l[i, j, 2] = twomulam * vx_x + lam * vy_y + cp * sxx_dx + lam_over_zp * syy_dy
                D_l[i, j, 3] = twomulam * vy_y + lam * vx_x + lam_over_zp * sxx_dx + cp * syy_dy
                D_l[i, j, 4] = mu * (vy_x + vx_y) + cs * sxy_dx + cs * sxy_dy

        for i in prange(nx_r):
            for j in range(ny):
                vx_x = 0.5 * (Dpx_r[i, j, 0] + Dmx_r[i, j, 0])
                vy_x = 0.5 * (Dpx_r[i, j, 1] + Dmx_r[i, j, 1])
                sxx_x = 0.5 * (Dpx_r[i, j, 2] + Dmx_r[i, j, 2])
                sxy_x = 0.5 * (Dpx_r[i, j, 4] + Dmx_r[i, j, 4])
                vx_y = 0.5 * (Dpy_r[i, j, 0] + Dmy_r[i, j, 0])
                vy_y = 0.5 * (Dpy_r[i, j, 1] + Dmy_r[i, j, 1])
                syy_y = 0.5 * (Dpy_r[i, j, 3] + Dmy_r[i, j, 3])
                sxy_y = 0.5 * (Dpy_r[i, j, 4] + Dmy_r[i, j, 4])
                vx_dx = 0.5 * (Dpx_r[i, j, 0] - Dmx_r[i, j, 0])
                vy_dx = 0.5 * (Dpx_r[i, j, 1] - Dmx_r[i, j, 1])
                sxx_dx = 0.5 * (Dpx_r[i, j, 2] - Dmx_r[i, j, 2])
                sxy_dx = 0.5 * (Dpx_r[i, j, 4] - Dmx_r[i, j, 4])
                vx_dy = 0.5 * (Dpy_r[i, j, 0] - Dmy_r[i, j, 0])
                vy_dy = 0.5 * (Dpy_r[i, j, 1] - Dmy_r[i, j, 1])
                syy_dy = 0.5 * (Dpy_r[i, j, 3] - Dmy_r[i, j, 3])
                sxy_dy = 0.5 * (Dpy_r[i, j, 4] - Dmy_r[i, j, 4])
                D_r[i, j, 0] = inv_rho * (sxx_x + sxy_y) + cp * vx_dx + cs * vx_dy
                D_r[i, j, 1] = inv_rho * (sxy_x + syy_y) + cs * vy_dx + cp * vy_dy
                D_r[i, j, 2] = twomulam * vx_x + lam * vy_y + cp * sxx_dx + lam_over_zp * syy_dy
                D_r[i, j, 3] = twomulam * vy_y + lam * vx_x + lam_over_zp * sxx_dx + cp * syy_dy
                D_r[i, j, 4] = mu * (vy_x + vx_y) + cs * sxy_dx + cs * sxy_dy
    else:
        for i in prange(nx_l):
            for j in range(ny):
                vz_x = 0.5 * (Dpx_l[i, j, 0] + Dmx_l[i, j, 0])
                sxz_x = 0.5 * (Dpx_l[i, j, 1] + Dmx_l[i, j, 1])
                syz_y = 0.5 * (Dpy_l[i, j, 2] + Dmy_l[i, j, 2])
                vz_y = 0.5 * (Dpy_l[i, j, 0] + Dmy_l[i, j, 0])
                vz_dx = 0.5 * (Dpx_l[i, j, 0] - Dmx_l[i, j, 0])
                sxz_dx = 0.5 * (Dpx_l[i, j, 1] - Dmx_l[i, j, 1])
                vz_dy = 0.5 * (Dpy_l[i, j, 0] - Dmy_l[i, j, 0])
                syz_dy = 0.5 * (Dpy_l[i, j, 2] - Dmy_l[i, j, 2])
                D_l[i, j, 0] = inv_rho * (sxz_x + syz_y) + cs * (vz_dx + vz_dy)
                D_l[i, j, 1] = mu * vz_x + cs * sxz_dx
                D_l[i, j, 2] = mu * vz_y + cs * syz_dy

        for i in prange(nx_r):
            for j in range(ny):
                vz_x = 0.5 * (Dpx_r[i, j, 0] + Dmx_r[i, j, 0])
                sxz_x = 0.5 * (Dpx_r[i, j, 1] + Dmx_r[i, j, 1])
                syz_y = 0.5 * (Dpy_r[i, j, 2] + Dmy_r[i, j, 2])
                vz_y = 0.5 * (Dpy_r[i, j, 0] + Dmy_r[i, j, 0])
                vz_dx = 0.5 * (Dpx_r[i, j, 0] - Dmx_r[i, j, 0])
                sxz_dx = 0.5 * (Dpx_r[i, j, 1] - Dmx_r[i, j, 1])
                vz_dy = 0.5 * (Dpy_r[i, j, 0] - Dmy_r[i, j, 0])
                syz_dy = 0.5 * (Dpy_r[i, j, 2] - Dmy_r[i, j, 2])
                D_r[i, j, 0] = inv_rho * (sxz_x + syz_y) + cs * (vz_dx + vz_dy)
                D_r[i, j, 1] = mu * vz_x + cs * sxz_dx
                D_r[i, j, 2] = mu * vz_y + cs * syz_dy


@njit(cache=True)
def _finish_rate_2d(D_l, D_r,
                     F_l, F_r,
                     slip, psi, dslip, dpsi,
                     fault_output0,
                     friction_params, Y_arr, Y0, t,
                     nx, ny, nf, dx, dy, hx, hy,
                     r_l, r_r,
                     rho, twomulam, mu,
                     mode, fric_flag, nuc_flag,
                     rs_nucleation_radius,
                     rs_nucleation_stress,
                     rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    if M0_src != 0.0:
        if math.fabs(x0_src) <= 0.5 * dx:
            _inject_source_interface_2d(D_l, D_r, t, nx, ny,
                                        x0_src, y0_src, t0_src, T_src, M0_src,
                                        source_moment, dx, dy, source_type_flag)
        elif x0_src < 0.0:
            _inject_source_2d(D_l, t, nx, ny,
                              -(nx - 1) * dx, x0_src, y0_src, t0_src, T_src, M0_src,
                              source_moment, dx, dy, source_type_flag)
        else:
            _inject_source_2d(D_r, t, nx, ny,
                              0.0, x0_src, y0_src, t0_src, T_src, M0_src,
                              source_moment, dx, dy, source_type_flag)

    _interface_kernel_2d(D_l, D_r, F_l, F_r,
                          slip, psi, dslip, dpsi,
                          friction_params, fault_output0,
                          nx, ny, nf, hx,
                          rho, twomulam, mu,
                          mode, t, Y_arr, Y0,
                          fric_flag, nuc_flag,
                          rs_nucleation_radius,
                          rs_nucleation_stress,
                          rs_nucleation_rise_time)

    r0_l = r_l[0]
    r0y = r_l[2]
    rny = r_l[3]
    r0_r = r_r[0]

    _bc_x_left(D_l, F_l, rho, twomulam, mu, hx, r0_l, mode)
    _bc_x_right(D_r, F_r, rho, twomulam, mu, hx, r0_r, nx, mode)
    _bc_y_bottom(D_l, F_l, rho, twomulam, mu, hy, r0y, mode)
    _bc_y_top(D_l, F_l, rho, twomulam, mu, hy, rny, ny, mode)
    _bc_y_bottom(D_r, F_r, rho, twomulam, mu, hy, r0y, mode)
    _bc_y_top(D_r, F_r, rho, twomulam, mu, hy, rny, ny, mode)


@njit(cache=True)
def _finish_rate_asym_2d(D_l, D_r,
                          F_l, F_r,
                          slip, psi, dslip, dpsi,
                          fault_output0,
                          friction_params, Y_arr, Y0, t,
                          nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy,
                          r_l, r_r,
                          rho, twomulam, mu,
                          mode, fric_flag, nuc_flag,
                          rs_nucleation_radius,
                          rs_nucleation_stress,
                          rs_nucleation_rise_time,
                          source_type_flag,
                          x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    if M0_src != 0.0:
        interface_width = 0.5 * min(dx_l, dx_r)
        if math.fabs(x0_src) <= interface_width:
            _inject_source_2d(D_l, t, nx_l, ny,
                              -(nx_l - 1) * dx_l, x0_src, y0_src, t0_src, T_src, 0.5 * M0_src,
                              source_moment, dx_l, dy, source_type_flag)
            _inject_source_2d(D_r, t, nx_r, ny,
                              0.0, x0_src, y0_src, t0_src, T_src, 0.5 * M0_src,
                              source_moment, dx_r, dy, source_type_flag)
        elif x0_src < 0.0:
            _inject_source_2d(D_l, t, nx_l, ny,
                              -(nx_l - 1) * dx_l, x0_src, y0_src, t0_src, T_src, M0_src,
                              source_moment, dx_l, dy, source_type_flag)
        else:
            _inject_source_2d(D_r, t, nx_r, ny,
                              0.0, x0_src, y0_src, t0_src, T_src, M0_src,
                              source_moment, dx_r, dy, source_type_flag)

    _interface_kernel_asym_2d(D_l, D_r, F_l, F_r,
                               slip, psi, dslip, dpsi,
                               friction_params, fault_output0,
                               nx_l, ny, nf, hx_l, hx_r,
                               rho, twomulam, mu,
                               mode, t, Y_arr, Y0,
                               fric_flag, nuc_flag,
                               rs_nucleation_radius,
                               rs_nucleation_stress,
                               rs_nucleation_rise_time)

    r0_l = r_l[0]
    r0y = r_l[2]
    rny = r_l[3]
    r0_r = r_r[0]

    _bc_x_left(D_l, F_l, rho, twomulam, mu, hx_l, r0_l, mode)
    _bc_x_right(D_r, F_r, rho, twomulam, mu, hx_r, r0_r, nx_r, mode)
    _bc_y_bottom(D_l, F_l, rho, twomulam, mu, hy, r0y, mode)
    _bc_y_top(D_l, F_l, rho, twomulam, mu, hy, rny, ny, mode)
    _bc_y_bottom(D_r, F_r, rho, twomulam, mu, hy, r0y, mode)
    _bc_y_top(D_r, F_r, rho, twomulam, mu, hy, rny, ny, mode)


@njit(cache=True)
def elastic_rate_asym_2d(D_l, D_r,
                          F_l, F_r,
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
                          x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _assemble_rates_asym_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                             rho, twomulam, mu, nx_l, nx_r, ny, mode)
    _finish_rate_asym_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_paired_asym_2d(D_l, D_r,
                                 F_l, F_r,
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
                                 x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    Dpx_l = np.empty_like(F_l)
    Dmx_l = np.empty_like(F_l)
    Dpy_l = np.empty_like(F_l)
    Dmy_l = np.empty_like(F_l)
    Dpx_r = np.empty_like(F_r)
    Dmx_r = np.empty_like(F_r)
    Dpy_r = np.empty_like(F_r)
    Dmy_r = np.empty_like(F_r)
    derivative_x_plus_2d(Dpx_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_plus_2d(Dpx_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _assemble_rates_upwind_asym_2d(D_l, D_r,
                                    Dpx_l, Dmx_l, Dpy_l, Dmy_l,
                                    Dpx_r, Dmx_r, Dpy_r, Dmy_r,
                                    rho, twomulam, mu, nx_l, nx_r, ny, mode)
    _finish_rate_asym_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_pml_asym_2d(D_l, D_r, aux_rate_l, aux_rate_r,
                              F_l, F_r, aux_l, aux_r,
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
                              sigma_x_l, sigma_x_r, sigma_y):
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    _apply_pml_aux_2d(DxF_l, DyF_l, aux_l, aux_rate_l, sigma_x_l, sigma_y, nx_l, ny, nf)
    _apply_pml_aux_2d(DxF_r, DyF_r, aux_r, aux_rate_r, sigma_x_r, sigma_y, nx_r, ny, nf)

    _assemble_rates_asym_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                             rho, twomulam, mu, nx_l, nx_r, ny, mode)
    _finish_rate_asym_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_paired_pml_asym_2d(D_l, D_r, aux_rate_l, aux_rate_r,
                                     F_l, F_r, aux_l, aux_r,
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
                                     sigma_x_l, sigma_x_r, sigma_y):
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    Dpx_l = np.empty_like(F_l)
    Dmx_l = np.empty_like(F_l)
    Dpy_l = np.empty_like(F_l)
    Dmy_l = np.empty_like(F_l)
    Dpx_r = np.empty_like(F_r)
    Dmx_r = np.empty_like(F_r)
    Dpy_r = np.empty_like(F_r)
    Dmy_r = np.empty_like(F_r)
    derivative_x_plus_2d(Dpx_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_plus_2d(Dpx_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    _apply_pml_aux_paired_2d(
        Dpx_l, Dmx_l, Dpy_l, Dmy_l, aux_l, aux_rate_l, sigma_x_l, sigma_y, nx_l, ny, nf)
    _apply_pml_aux_paired_2d(
        Dpx_r, Dmx_r, Dpy_r, Dmy_r, aux_r, aux_rate_r, sigma_x_r, sigma_y, nx_r, ny, nf)

    _assemble_rates_upwind_asym_2d(D_l, D_r,
                                    Dpx_l, Dmx_l, Dpy_l, Dmy_l,
                                    Dpx_r, Dmx_r, Dpy_r, Dmy_r,
                                    rho, twomulam, mu, nx_l, nx_r, ny, mode)
    _finish_rate_asym_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_q_asym_2d(D_l, D_r, q_rate_l, q_rate_r,
                            F_l, F_r, q_l, q_r, q_id_l, q_id_r,
                            slip, psi, dslip, dpsi, fault_output0,
                            friction_params, Y_arr, Y0, t,
                            nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                            fd_type_code, sbp_family_code, r_l, r_r,
                            rho, twomulam, mu, mode, fric_flag, nuc_flag,
                            rs_nucleation_radius, rs_nucleation_stress,
                            rs_nucleation_rise_time, source_type_flag,
                            x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                            tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code):
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)
    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    _assemble_rates_asym_2d(
        D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
        rho, twomulam, mu, nx_l, nx_r, ny, mode)
    _apply_q_memory_side(
        D_l, q_l, q_rate_l, q_id_l, tau_p, weight_p, tau_s, weight_s,
        nx_l, ny, n_mech, q_storage_code, mode)
    _apply_q_memory_side(
        D_r, q_r, q_rate_r, q_id_r, tau_p, weight_p, tau_s, weight_s,
        nx_r, ny, n_mech, q_storage_code, mode)
    _finish_rate_asym_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_paired_q_asym_2d(D_l, D_r, q_rate_l, q_rate_r,
                                   F_l, F_r, q_l, q_r, q_id_l, q_id_r,
                                   slip, psi, dslip, dpsi, fault_output0,
                                   friction_params, Y_arr, Y0, t,
                                   nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
                                   fd_type_code, sbp_family_code, r_l, r_r,
                                   rho, twomulam, mu, mode, fric_flag, nuc_flag,
                                   rs_nucleation_radius, rs_nucleation_stress,
                                   rs_nucleation_rise_time, source_type_flag,
                                   x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                                   tau_p, weight_p, tau_s, weight_s,
                                   n_mech, q_storage_code):
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)
    Dpx_l = np.empty_like(F_l)
    Dmx_l = np.empty_like(F_l)
    Dpy_l = np.empty_like(F_l)
    Dmy_l = np.empty_like(F_l)
    Dpx_r = np.empty_like(F_r)
    Dmx_r = np.empty_like(F_r)
    Dpy_r = np.empty_like(F_r)
    Dmy_r = np.empty_like(F_r)
    derivative_x_plus_2d(
        Dpx_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(
        Dmx_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(
        Dpy_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(
        Dmy_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_plus_2d(
        Dpx_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(
        Dmx_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(
        Dpy_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(
        Dmy_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    _assemble_rates_upwind_asym_2d(
        D_l, D_r, Dpx_l, Dmx_l, Dpy_l, Dmy_l, Dpx_r, Dmx_r, Dpy_r, Dmy_r,
        rho, twomulam, mu, nx_l, nx_r, ny, mode)
    _apply_q_memory_side(
        D_l, q_l, q_rate_l, q_id_l, tau_p, weight_p, tau_s, weight_s,
        nx_l, ny, n_mech, q_storage_code, mode)
    _apply_q_memory_side(
        D_r, q_r, q_rate_r, q_id_r, tau_p, weight_p, tau_s, weight_s,
        nx_r, ny, n_mech, q_storage_code, mode)
    _finish_rate_asym_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_pml_q_asym_2d(
        D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
        F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code):
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)
    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    _apply_pml_aux_2d(
        DxF_l, DyF_l, aux_l, aux_rate_l, sigma_x_l, sigma_y, nx_l, ny, nf)
    _apply_pml_aux_2d(
        DxF_r, DyF_r, aux_r, aux_rate_r, sigma_x_r, sigma_y, nx_r, ny, nf)
    _assemble_rates_asym_2d(
        D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
        rho, twomulam, mu, nx_l, nx_r, ny, mode)
    _apply_q_memory_side(
        D_l, q_l, q_rate_l, q_id_l, tau_p, weight_p, tau_s, weight_s,
        nx_l, ny, n_mech, q_storage_code, mode)
    _apply_q_memory_side(
        D_r, q_r, q_rate_r, q_id_r, tau_p, weight_p, tau_s, weight_s,
        nx_r, ny, n_mech, q_storage_code, mode)
    _finish_rate_asym_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_paired_pml_q_asym_2d(
        D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
        F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, order,
        fd_type_code, sbp_family_code, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
        sigma_x_l, sigma_x_r, sigma_y,
        tau_p, weight_p, tau_s, weight_s, n_mech, q_storage_code):
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)
    Dpx_l = np.empty_like(F_l)
    Dmx_l = np.empty_like(F_l)
    Dpy_l = np.empty_like(F_l)
    Dmy_l = np.empty_like(F_l)
    Dpx_r = np.empty_like(F_r)
    Dmx_r = np.empty_like(F_r)
    Dpy_r = np.empty_like(F_r)
    Dmy_r = np.empty_like(F_r)
    derivative_x_plus_2d(
        Dpx_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(
        Dmx_l, F_l, nx_l, ny, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(
        Dpy_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(
        Dmy_l, F_l, nx_l, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_plus_2d(
        Dpx_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(
        Dmx_r, F_r, nx_r, ny, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(
        Dpy_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(
        Dmy_r, F_r, nx_r, ny, nf, dy, order, fd_type_code, sbp_family_code)
    _apply_pml_aux_paired_2d(
        Dpx_l, Dmx_l, Dpy_l, Dmy_l,
        aux_l, aux_rate_l, sigma_x_l, sigma_y, nx_l, ny, nf)
    _apply_pml_aux_paired_2d(
        Dpx_r, Dmx_r, Dpy_r, Dmy_r,
        aux_r, aux_rate_r, sigma_x_r, sigma_y, nx_r, ny, nf)
    _assemble_rates_upwind_asym_2d(
        D_l, D_r, Dpx_l, Dmx_l, Dpy_l, Dmy_l, Dpx_r, Dmx_r, Dpy_r, Dmy_r,
        rho, twomulam, mu, nx_l, nx_r, ny, mode)
    _apply_q_memory_side(
        D_l, q_l, q_rate_l, q_id_l, tau_p, weight_p, tau_s, weight_s,
        nx_l, ny, n_mech, q_storage_code, mode)
    _apply_q_memory_side(
        D_r, q_r, q_rate_r, q_id_r, tau_p, weight_p, tau_s, weight_s,
        nx_r, ny, n_mech, q_storage_code, mode)
    _finish_rate_asym_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx_l, nx_r, ny, nf, dx_l, dx_r, dy, hx_l, hx_r, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_2d(D_l, D_r,
                     F_l, F_r,
                     slip, psi, dslip, dpsi,
                     fault_output0,
                     friction_params, Y_arr, Y0, t,
                     nx, ny, nf, dx, dy, order,
                     fd_type_code, sbp_family_code,
                     r_l, r_r,
                     rho, twomulam, mu,
                     mode, fric_flag, nuc_flag,
                     rs_nucleation_radius,
                     rs_nucleation_stress,
                     rs_nucleation_rise_time,
                     source_type_flag,
                     x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    """Compute central SBP rates for one RK4 stage in place."""
    hx = boundary_weight_2d(order, dx, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _assemble_rates_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                        rho, twomulam, mu, nx, ny, mode)
    _finish_rate_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, hx, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_paired_2d(D_l, D_r,
                            F_l, F_r,
                            slip, psi, dslip, dpsi,
                            fault_output0,
                            friction_params, Y_arr, Y0, t,
                            nx, ny, nf, dx, dy, order,
                            fd_type_code, sbp_family_code,
                            r_l, r_r,
                            rho, twomulam, mu,
                            mode, fric_flag, nuc_flag,
                            rs_nucleation_radius,
                            rs_nucleation_stress,
                            rs_nucleation_rise_time,
                            source_type_flag,
                            x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    """Compute paired upwind/DRP SBP rates for one RK4 stage in place."""
    hx = boundary_weight_2d(order, dx, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    Dpx_l = np.empty_like(F_l)
    Dmx_l = np.empty_like(F_l)
    Dpy_l = np.empty_like(F_l)
    Dmy_l = np.empty_like(F_l)
    Dpx_r = np.empty_like(F_r)
    Dmx_r = np.empty_like(F_r)
    Dpy_r = np.empty_like(F_r)
    Dmy_r = np.empty_like(F_r)
    derivative_x_plus_2d(Dpx_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_plus_2d(Dpx_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _assemble_rates_upwind_2d(D_l, D_r,
                               Dpx_l, Dmx_l, Dpy_l, Dmy_l,
                               Dpx_r, Dmx_r, Dpy_r, Dmy_r,
                               rho, twomulam, mu, nx, ny, mode)
    _finish_rate_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, hx, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_pml_2d(D_l, D_r, aux_rate_l, aux_rate_r,
                         F_l, F_r, aux_l, aux_r,
                         slip, psi, dslip, dpsi,
                         fault_output0,
                         friction_params, Y_arr, Y0, t,
                         nx, ny, nf, dx, dy, order,
                         fd_type_code, sbp_family_code,
                         r_l, r_r,
                         rho, twomulam, mu,
                         mode, fric_flag, nuc_flag,
                         rs_nucleation_radius,
                         rs_nucleation_stress,
                         rs_nucleation_rise_time,
                         source_type_flag,
                         x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                         sigma_x_l, sigma_x_r, sigma_y):
    """Compute central SBP rates with unsplit auxiliary-variable PML."""
    hx = boundary_weight_2d(order, dx, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _apply_pml_aux_2d(DxF_l, DyF_l, aux_l, aux_rate_l, sigma_x_l, sigma_y, nx, ny, nf)
    _apply_pml_aux_2d(DxF_r, DyF_r, aux_r, aux_rate_r, sigma_x_r, sigma_y, nx, ny, nf)

    _assemble_rates_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                        rho, twomulam, mu, nx, ny, mode)
    _finish_rate_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, hx, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_q_2d(D_l, D_r, q_rate_l, q_rate_r,
                       F_l, F_r, q_l, q_r, q_id_l, q_id_r,
                       slip, psi, dslip, dpsi,
                       fault_output0,
                       friction_params, Y_arr, Y0, t,
                       nx, ny, nf, dx, dy, order,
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
    """Compute central SBP rates with Mode II Q memory."""
    hx = boundary_weight_2d(order, dx, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _assemble_rates_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                        rho, twomulam, mu, nx, ny, mode)
    _apply_q_memory(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                    q_id_l, q_id_r, tau_p, weight_p, tau_s, weight_s,
                    nx, ny, n_mech, q_storage_code, mode)
    _finish_rate_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, hx, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_pml_q_2d(D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
                           F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
                           slip, psi, dslip, dpsi,
                           fault_output0,
                           friction_params, Y_arr, Y0, t,
                           nx, ny, nf, dx, dy, order,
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
    """Compute central SBP rates with unsplit PML and Mode II Q."""
    hx = boundary_weight_2d(order, dx, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _apply_pml_aux_2d(DxF_l, DyF_l, aux_l, aux_rate_l, sigma_x_l, sigma_y, nx, ny, nf)
    _apply_pml_aux_2d(DxF_r, DyF_r, aux_r, aux_rate_r, sigma_x_r, sigma_y, nx, ny, nf)

    _assemble_rates_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                        rho, twomulam, mu, nx, ny, mode)
    _apply_q_memory(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                    q_id_l, q_id_r, tau_p, weight_p, tau_s, weight_s,
                    nx, ny, n_mech, q_storage_code, mode)
    _finish_rate_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, hx, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_paired_q_2d(D_l, D_r, q_rate_l, q_rate_r,
                              F_l, F_r, q_l, q_r, q_id_l, q_id_r,
                              slip, psi, dslip, dpsi,
                              fault_output0,
                              friction_params, Y_arr, Y0, t,
                              nx, ny, nf, dx, dy, order,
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
    """Compute paired upwind/DRP SBP rates with Mode II Q memory."""
    hx = boundary_weight_2d(order, dx, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    Dpx_l = np.empty_like(F_l)
    Dmx_l = np.empty_like(F_l)
    Dpy_l = np.empty_like(F_l)
    Dmy_l = np.empty_like(F_l)
    Dpx_r = np.empty_like(F_r)
    Dmx_r = np.empty_like(F_r)
    Dpy_r = np.empty_like(F_r)
    Dmy_r = np.empty_like(F_r)
    derivative_x_plus_2d(Dpx_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_plus_2d(Dpx_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _assemble_rates_upwind_2d(D_l, D_r,
                               Dpx_l, Dmx_l, Dpy_l, Dmy_l,
                               Dpx_r, Dmx_r, Dpy_r, Dmy_r,
                               rho, twomulam, mu, nx, ny, mode)
    _apply_q_memory(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                    q_id_l, q_id_r, tau_p, weight_p, tau_s, weight_s,
                    nx, ny, n_mech, q_storage_code, mode)
    _finish_rate_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, hx, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_paired_pml_q_2d(D_l, D_r, aux_rate_l, aux_rate_r, q_rate_l, q_rate_r,
                                  F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
                                  slip, psi, dslip, dpsi,
                                  fault_output0,
                                  friction_params, Y_arr, Y0, t,
                                  nx, ny, nf, dx, dy, order,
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
    """Compute paired upwind/DRP SBP rates with unsplit PML and Mode II Q."""
    hx = boundary_weight_2d(order, dx, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    Dpx_l = np.empty_like(F_l)
    Dmx_l = np.empty_like(F_l)
    Dpy_l = np.empty_like(F_l)
    Dmy_l = np.empty_like(F_l)
    Dpx_r = np.empty_like(F_r)
    Dmx_r = np.empty_like(F_r)
    Dpy_r = np.empty_like(F_r)
    Dmy_r = np.empty_like(F_r)
    derivative_x_plus_2d(Dpx_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_plus_2d(Dpx_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _apply_pml_aux_paired_2d(
        Dpx_l, Dmx_l, Dpy_l, Dmy_l, aux_l, aux_rate_l, sigma_x_l, sigma_y, nx, ny, nf)
    _apply_pml_aux_paired_2d(
        Dpx_r, Dmx_r, Dpy_r, Dmy_r, aux_r, aux_rate_r, sigma_x_r, sigma_y, nx, ny, nf)

    _assemble_rates_upwind_2d(D_l, D_r,
                               Dpx_l, Dmx_l, Dpy_l, Dmy_l,
                               Dpx_r, Dmx_r, Dpy_r, Dmy_r,
                               rho, twomulam, mu, nx, ny, mode)
    _apply_q_memory(D_l, D_r, q_l, q_r, q_rate_l, q_rate_r,
                    q_id_l, q_id_r, tau_p, weight_p, tau_s, weight_s,
                    nx, ny, n_mech, q_storage_code, mode)
    _finish_rate_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, hx, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(cache=True)
def elastic_rate_paired_pml_2d(D_l, D_r, aux_rate_l, aux_rate_r,
                                F_l, F_r, aux_l, aux_r,
                                slip, psi, dslip, dpsi,
                                fault_output0,
                                friction_params, Y_arr, Y0, t,
                                nx, ny, nf, dx, dy, order,
                                fd_type_code, sbp_family_code,
                                r_l, r_r,
                                rho, twomulam, mu,
                                mode, fric_flag, nuc_flag,
                                rs_nucleation_radius,
                                rs_nucleation_stress,
                                rs_nucleation_rise_time,
                                source_type_flag,
                                x0_src, y0_src, t0_src, T_src, M0_src, source_moment,
                                sigma_x_l, sigma_x_r, sigma_y):
    """Compute paired upwind/DRP SBP rates with unsplit auxiliary-variable PML."""
    hx = boundary_weight_2d(order, dx, fd_type_code, sbp_family_code)
    hy = boundary_weight_2d(order, dy, fd_type_code, sbp_family_code)

    Dpx_l = np.empty_like(F_l)
    Dmx_l = np.empty_like(F_l)
    Dpy_l = np.empty_like(F_l)
    Dmy_l = np.empty_like(F_l)
    Dpx_r = np.empty_like(F_r)
    Dmx_r = np.empty_like(F_r)
    Dpy_r = np.empty_like(F_r)
    Dmy_r = np.empty_like(F_r)
    derivative_x_plus_2d(Dpx_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_l, F_l, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_l, F_l, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_x_plus_2d(Dpx_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_x_minus_2d(Dmx_r, F_r, nx, ny, nf, dx, order, fd_type_code, sbp_family_code)
    derivative_y_plus_2d(Dpy_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)
    derivative_y_minus_2d(Dmy_r, F_r, nx, ny, nf, dy, order, fd_type_code, sbp_family_code)

    _apply_pml_aux_paired_2d(
        Dpx_l, Dmx_l, Dpy_l, Dmy_l, aux_l, aux_rate_l, sigma_x_l, sigma_y, nx, ny, nf)
    _apply_pml_aux_paired_2d(
        Dpx_r, Dmx_r, Dpy_r, Dmy_r, aux_r, aux_rate_r, sigma_x_r, sigma_y, nx, ny, nf)

    _assemble_rates_upwind_2d(D_l, D_r,
                               Dpx_l, Dmx_l, Dpy_l, Dmy_l,
                               Dpx_r, Dmx_r, Dpy_r, Dmy_r,
                               rho, twomulam, mu, nx, ny, mode)
    _finish_rate_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        nx, ny, nf, dx, dy, hx, hy, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)


@njit(parallel=True, cache=True)
def _assemble_rates_ncf_l_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                               rho, twomulam, mu, nx_l, nx_r, ny_l, ny_r, mode):
    """Assemble central elastic rates for nonconforming y grids (left ny_l, right ny_r)."""
    inv_rho = 1.0 / rho
    lam = twomulam - 2.0 * mu

    if mode == 2:
        for i in prange(nx_l):
            for j in range(ny_l):
                D_l[i, j, 0] = inv_rho * (DxF_l[i, j, 2] + DyF_l[i, j, 4])
                D_l[i, j, 1] = inv_rho * (DxF_l[i, j, 4] + DyF_l[i, j, 3])
                D_l[i, j, 2] = twomulam * DxF_l[i, j, 0] + lam * DyF_l[i, j, 1]
                D_l[i, j, 3] = twomulam * DyF_l[i, j, 1] + lam * DxF_l[i, j, 0]
                D_l[i, j, 4] = mu * (DyF_l[i, j, 0] + DxF_l[i, j, 1])
        for i in prange(nx_r):
            for j in range(ny_r):
                D_r[i, j, 0] = inv_rho * (DxF_r[i, j, 2] + DyF_r[i, j, 4])
                D_r[i, j, 1] = inv_rho * (DxF_r[i, j, 4] + DyF_r[i, j, 3])
                D_r[i, j, 2] = twomulam * DxF_r[i, j, 0] + lam * DyF_r[i, j, 1]
                D_r[i, j, 3] = twomulam * DyF_r[i, j, 1] + lam * DxF_r[i, j, 0]
                D_r[i, j, 4] = mu * (DyF_r[i, j, 0] + DxF_r[i, j, 1])
    else:
        for i in prange(nx_l):
            for j in range(ny_l):
                D_l[i, j, 0] = inv_rho * (DxF_l[i, j, 1] + DyF_l[i, j, 2])
                D_l[i, j, 1] = mu * DxF_l[i, j, 0]
                D_l[i, j, 2] = mu * DyF_l[i, j, 0]
        for i in prange(nx_r):
            for j in range(ny_r):
                D_r[i, j, 0] = inv_rho * (DxF_r[i, j, 1] + DyF_r[i, j, 2])
                D_r[i, j, 1] = mu * DxF_r[i, j, 0]
                D_r[i, j, 2] = mu * DyF_r[i, j, 0]


@njit(cache=True)
def _finish_rate_ncf_2d(D_l, D_r, F_l, F_r,
                         slip, psi, dslip, dpsi, fault_output0,
                         friction_params, Y_arr, Y0, t,
                         P, R,
                         nx_l, nx_r, ny_l, ny_r, nf, dx_l, dx_r, dy_l, dy_r,
                         hx_l, hx_r, hy_l, hy_r,
                         r_l, r_r,
                         rho, twomulam, mu,
                         mode, fric_flag, nuc_flag,
                         rs_nucleation_radius, rs_nucleation_stress,
                         rs_nucleation_rise_time,
                         source_type_flag,
                         x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    """Apply boundary conditions, source, and interface for nonconforming y grids."""
    if M0_src != 0.0:
        interface_width = 0.5 * min(dx_l, dx_r)
        if math.fabs(x0_src) <= interface_width:
            _inject_source_2d(D_l, t, nx_l, ny_l,
                              -(nx_l - 1) * dx_l, x0_src, y0_src, t0_src, T_src,
                              0.5 * M0_src, source_moment, dx_l, dy_l, source_type_flag)
            _inject_source_2d(D_r, t, nx_r, ny_r,
                              0.0, x0_src, y0_src, t0_src, T_src,
                              0.5 * M0_src, source_moment, dx_r, dy_r, source_type_flag)
        elif x0_src < 0.0:
            _inject_source_2d(D_l, t, nx_l, ny_l,
                              -(nx_l - 1) * dx_l, x0_src, y0_src, t0_src, T_src,
                              M0_src, source_moment, dx_l, dy_l, source_type_flag)
        else:
            _inject_source_2d(D_r, t, nx_r, ny_r,
                              0.0, x0_src, y0_src, t0_src, T_src,
                              M0_src, source_moment, dx_r, dy_r, source_type_flag)

    # Interface coupling: left is always the fine block (ny_l >= ny_r guaranteed by caller)
    _interface_kernel_ncf_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi,
        friction_params, fault_output0,
        P, R,
        nx_l, ny_l, ny_r, nf, hx_l, hx_r,
        rho, twomulam, mu,
        mode, t, Y_arr, Y0,
        fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time)

    r0_l = r_l[0]
    r0y_l = r_l[2]
    rny_l = r_l[3]
    r0_r = r_r[0]
    r0y_r = r_r[2]
    rny_r = r_r[3]

    _bc_x_left(D_l, F_l, rho, twomulam, mu, hx_l, r0_l, mode)
    _bc_x_right(D_r, F_r, rho, twomulam, mu, hx_r, r0_r, nx_r, mode)
    _bc_y_bottom(D_l, F_l, rho, twomulam, mu, hy_l, r0y_l, mode)
    _bc_y_top(D_l, F_l, rho, twomulam, mu, hy_l, rny_l, ny_l, mode)
    _bc_y_bottom(D_r, F_r, rho, twomulam, mu, hy_r, r0y_r, mode)
    _bc_y_top(D_r, F_r, rho, twomulam, mu, hy_r, rny_r, ny_r, mode)


@njit(cache=True)
def elastic_rate_ncf_2d(D_l, D_r, F_l, F_r,
                         slip, psi, dslip, dpsi, fault_output0,
                         friction_params, Y_arr, Y0, t,
                         P, R,
                         nx_l, nx_r, ny_l, ny_r, nf,
                         dx_l, dx_r, dy_l, dy_r, order,
                         fd_type_code, sbp_family_code,
                         r_l, r_r,
                         rho, twomulam, mu,
                         mode, fric_flag, nuc_flag,
                         rs_nucleation_radius, rs_nucleation_stress,
                         rs_nucleation_rise_time,
                         source_type_flag,
                         x0_src, y0_src, t0_src, T_src, M0_src, source_moment):
    """Elastic rate for SAT central FD with nonconforming y grids.

    Left block has ny_l points, right block has ny_r points.
    P[ny_l, ny_r] and R[ny_r, ny_l] are the SBP projection operators.
    Left is assumed to be the fine block (ny_l >= ny_r); caller must ensure this.
    """
    hx_l = boundary_weight_2d(order, dx_l, fd_type_code, sbp_family_code)
    hx_r = boundary_weight_2d(order, dx_r, fd_type_code, sbp_family_code)
    hy_l = boundary_weight_2d(order, dy_l, fd_type_code, sbp_family_code)
    hy_r = boundary_weight_2d(order, dy_r, fd_type_code, sbp_family_code)

    DxF_l = np.empty_like(F_l)
    DyF_l = np.empty_like(F_l)
    DxF_r = np.empty_like(F_r)
    DyF_r = np.empty_like(F_r)
    derivative_x_2d(DxF_l, F_l, nx_l, ny_l, nf, dx_l, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_l, F_l, nx_l, ny_l, nf, dy_l, order, fd_type_code, sbp_family_code)
    derivative_x_2d(DxF_r, F_r, nx_r, ny_r, nf, dx_r, order, fd_type_code, sbp_family_code)
    derivative_y_2d(DyF_r, F_r, nx_r, ny_r, nf, dy_r, order, fd_type_code, sbp_family_code)

    _assemble_rates_ncf_l_2d(D_l, D_r, DxF_l, DyF_l, DxF_r, DyF_r,
                               rho, twomulam, mu, nx_l, nx_r, ny_l, ny_r, mode)
    _finish_rate_ncf_2d(
        D_l, D_r, F_l, F_r,
        slip, psi, dslip, dpsi, fault_output0,
        friction_params, Y_arr, Y0, t,
        P, R,
        nx_l, nx_r, ny_l, ny_r, nf, dx_l, dx_r, dy_l, dy_r,
        hx_l, hx_r, hy_l, hy_r, r_l, r_r,
        rho, twomulam, mu, mode, fric_flag, nuc_flag,
        rs_nucleation_radius, rs_nucleation_stress, rs_nucleation_rise_time,
        source_type_flag, x0_src, y0_src, t0_src, T_src, M0_src, source_moment)
